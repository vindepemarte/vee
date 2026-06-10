"""ffmpeg/ffprobe helpers shared by all stages."""
from __future__ import annotations

import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

def _resolve_bin(name: str, env_var: str) -> str:
    """Prefer an explicit env override, then the full build in ~/.vee/bin
    (brew's ffmpeg 8.x is built without libass), then PATH."""
    import os
    from pathlib import Path as _P
    override = os.environ.get(env_var)
    if override:
        return override
    local = _P.home() / ".vee" / "bin" / name
    return str(local) if local.exists() else name


FFMPEG = _resolve_bin("ffmpeg", "VEE_FFMPEG")
FFPROBE = _resolve_bin("ffprobe", "VEE_FFPROBE")

VIDEO_EXTS = {".mov", ".mp4", ".mkv", ".webm", ".m4v", ".avi"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".aiff"}


class MediaError(RuntimeError):
    pass


def ffprobe_json(path: Path) -> dict:
    cmd = [FFPROBE, "-v", "error", "-print_format", "json",
           "-show_format", "-show_streams", str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise MediaError(f"ffprobe failed for {path}: {out.stderr.strip()[:300]}")
    return json.loads(out.stdout)


def probe(path: Path) -> dict:
    """Compact probe summary: duration, video stream info, audio presence."""
    data = ffprobe_json(path)
    fmt = data.get("format", {})
    duration = float(fmt.get("duration", 0.0) or 0.0)
    v = next((s for s in data["streams"] if s["codec_type"] == "video"
              and s.get("disposition", {}).get("attached_pic", 0) != 1), None)
    a = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    fps = None
    if v and v.get("avg_frame_rate") and v["avg_frame_rate"] != "0/0":
        num, den = v["avg_frame_rate"].split("/")
        if float(den) != 0:
            fps = float(num) / float(den)
    return {
        "duration_s": duration,
        "width": int(v["width"]) if v else None,
        "height": int(v["height"]) if v else None,
        "fps": fps,
        "has_video": v is not None,
        "has_audio": a is not None,
        "audio_sample_rate": int(a["sample_rate"]) if a else None,
    }


def run_ffmpeg(args: Sequence[str], *, duration_s: float | None = None,
               on_progress: Callable[[float], None] | None = None,
               cwd: Path | None = None) -> None:
    """Run ffmpeg, optionally parsing `-progress` output into a 0..1 callback."""
    cmd = [FFMPEG, "-hide_banner", "-y", "-nostdin"]
    if on_progress and duration_s:
        cmd += ["-progress", "pipe:1", "-loglevel", "error"]
    else:
        cmd += ["-loglevel", "error"]
    cmd += list(args)

    logging.getLogger("vee.ffmpeg").debug("run: %s", " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, cwd=str(cwd) if cwd else None)
    stderr_chunks: list[str] = []
    if on_progress and duration_s and proc.stdout:
        for line in proc.stdout:
            m = re.match(r"out_time_us=(\d+)", line.strip())
            if m:
                on_progress(min(int(m.group(1)) / 1e6 / duration_s, 1.0))
    _, stderr = proc.communicate()
    if stderr:
        stderr_chunks.append(stderr)
    if proc.returncode != 0:
        raise MediaError(
            f"ffmpeg failed ({proc.returncode}): {' '.join(cmd)}\n"
            + "".join(stderr_chunks)[-2000:]
        )


def extract_audio_wav(src: Path, dst: Path, *, sample_rate: int = 48000,
                      mono: bool = True, start_s: float | None = None,
                      duration_s: float | None = None) -> Path:
    args: list[str] = []
    if start_s:
        args += ["-ss", f"{start_s:.3f}"]
    args += ["-i", str(src)]
    if duration_s:
        args += ["-t", f"{duration_s:.3f}"]
    args += ["-vn", "-acodec", "pcm_s16le", "-ar", str(sample_rate)]
    if mono:
        args += ["-ac", "1"]
    args += [str(dst)]
    run_ffmpeg(args)
    return dst


def load_wav_mono(path: Path, target_rate: int = 8000) -> tuple[np.ndarray, int]:
    """Load audio as mono float32 at `target_rate` (decoded via ffmpeg pipe)."""
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-f", "f32le",
           "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(target_rate), "pipe:1"]
    out = subprocess.run(cmd, capture_output=True)
    if out.returncode != 0:
        raise MediaError(f"audio decode failed for {path}: {out.stderr[-300:]!r}")
    return np.frombuffer(out.stdout, dtype=np.float32), target_rate


def measure_loudness(path: Path) -> dict:
    """First-pass EBU R128 measurement via loudnorm print_format=json."""
    cmd = [FFMPEG, "-hide_banner", "-nostdin", "-i", str(path),
           "-af", "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json",
           "-f", "null", "-"]
    out = subprocess.run(cmd, capture_output=True, text=True)
    m = re.search(r"\{[^{}]+\}", out.stderr[-3000:], re.S)
    if not m:
        raise MediaError(f"loudnorm measurement failed for {path}")
    return json.loads(m.group(0))
