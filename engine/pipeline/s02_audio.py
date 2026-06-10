"""S02 — Audio enhancement: denoise → EQ/compress → two-pass loudness norm.

Produces work/voice_enhanced.wav (48kHz mono) in the MASTER timebase.
Chain:
  1. DeepFilterNet denoise (optional, config audio.denoise)
  2. high-pass (rumble), presence EQ (+body), gentle compression
  3. two-pass EBU R128 loudnorm to target (-14 LUFS YouTube default)
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

from ..context import PipelineContext
from ..media import MediaError, extract_audio_wav, measure_loudness, run_ffmpeg

log = logging.getLogger("vee.audio")

STAGE = "audio"


def run(ctx: PipelineContext) -> None:
    cfg = ctx.cfg.audio
    src = ctx.master_audio_path
    duration = (ctx.inputs.voice or ctx.inputs.screen).duration_s

    with tempfile.TemporaryDirectory(prefix="vee_audio_") as td:
        tmp = Path(td)
        raw = tmp / "raw.wav"
        ctx.progress(STAGE, 0.05, "extracting master audio")
        extract_audio_wav(src, raw, sample_rate=48000, mono=True)

        stage_in = raw
        if cfg.denoise:
            ctx.progress(STAGE, 0.15, "denoising (DeepFilterNet)")
            denoised = _deepfilter(raw, tmp)
            if denoised is not None:
                stage_in = denoised
            else:
                log.warning("DeepFilterNet unavailable/failed — continuing without denoise")

        # Pass 1: measure loudness on the EQ'd/compressed signal.
        ctx.progress(STAGE, 0.55, "measuring loudness")
        shaped = tmp / "shaped.wav"
        run_ffmpeg(["-i", str(stage_in), "-af", _shaping_chain(cfg), str(shaped)],
                   duration_s=duration)
        measured = measure_loudness(shaped)

        # Pass 2: linear loudnorm with measured values.
        ctx.progress(STAGE, 0.75, "normalizing loudness")
        ln = (
            f"loudnorm=I={cfg.target_lufs}:TP={cfg.true_peak}:LRA={cfg.lra}"
            f":measured_I={measured['input_i']}:measured_TP={measured['input_tp']}"
            f":measured_LRA={measured['input_lra']}"
            f":measured_thresh={measured['input_thresh']}"
            f":offset={measured['target_offset']}:linear=true"
        )
        run_ffmpeg(
            ["-i", str(shaped), "-af", ln, "-ar", "48000",
             str(ctx.paths.voice_enhanced)],
            duration_s=duration,
            on_progress=lambda f: ctx.progress(STAGE, 0.75 + 0.25 * f, "normalizing"),
        )

    log.info("audio: enhanced master written to %s", ctx.paths.voice_enhanced)


def _shaping_chain(cfg) -> str:
    """High-pass + presence EQ + soft compression: the 'full voice' treatment."""
    return ",".join([
        f"highpass=f={cfg.highpass_hz}",
        # low-mid warmth and presence lift give the voice body
        f"equalizer=f=180:t=q:w=1:g=1.5",
        f"equalizer=f=3000:t=q:w=1:g={cfg.presence_eq_db}",
        f"equalizer=f=10000:t=q:w=2:g=1.5",
        "acompressor=threshold=-18dB:ratio=3:attack=15:release=120:makeup=4",
        "alimiter=limit=-1.5dB:level=false",
    ])


def _deepfilter(raw: Path, tmp: Path) -> Path | None:
    """Run DeepFilterNet via its CLI (`deepFilter`). Returns None on failure."""
    exe = shutil.which("deepFilter")
    cmd = [exe] if exe else [str(_venv_bin("deepFilter"))]
    if not Path(cmd[0]).exists():
        return None
    out_dir = tmp / "df"
    out_dir.mkdir(exist_ok=True)
    try:
        subprocess.run(cmd + [str(raw), "-o", str(out_dir)],
                       check=True, capture_output=True, timeout=3600)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        log.warning("deepFilter failed: %s", e)
        return None
    produced = list(out_dir.glob("*.wav"))
    return produced[0] if produced else None


def _venv_bin(name: str) -> Path:
    import sys
    return Path(sys.executable).parent / name
