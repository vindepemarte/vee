"""ffmpeg filtergraph construction + segment/final rendering.

Strategy: render each timeline segment to its own canonical file
(same codec/size/fps/audio params), stream-copy concat them, then run one
final pass that burns captions, applies overlay assets and mixes SFX.
Re-encoding per segment makes every cut frame-accurate.
"""
from __future__ import annotations

import logging
import shlex
import subprocess
from pathlib import Path
from typing import Callable

from ..config import RenderCfg
from ..media import FFMPEG, MediaError, run_ffmpeg
from ..models import Insertion, ProjectInputs, SFXCue
from .timeline import CardSegment, FootageSegment, RenderPlan

log = logging.getLogger("vee.ffgraph")

AUDIO_ARGS = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]


def _video_args(cfg: RenderCfg) -> list[str]:
    args = ["-c:v", cfg.encoder, "-b:v", cfg.bitrate, "-pix_fmt", "yuv420p"]
    if cfg.encoder == "h264_videotoolbox":
        args += ["-allow_sw", "1", "-realtime", "0"]
    return args


# ------------------------------------------------------------------ layouts

def _screen_chain(label_in: str, label_out: str, w: int, h: int, fps: float,
                  zoom: tuple[float, float, float, float] | None = None) -> str:
    z = ""
    if zoom:
        zx, zy, zw, zh = zoom
        z = (f"crop=w=iw*{zw:.4f}:h=ih*{zh:.4f}"
             f":x=iw*{zx:.4f}:y=ih*{zy:.4f},")
    return (f"[{label_in}]{z}scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=0x101014,"
            f"setsar=1,fps={fps}[{label_out}]")


def _camera_full_chain(label_in: str, label_out: str, w: int, h: int,
                       fps: float) -> str:
    return (f"[{label_in}]scale={w}:{h}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h},setsar=1,fps={fps}[{label_out}]")


def _camera_pip_chain(label_in: str, label_out: str, pip_px: int, radius: int,
                      fps: float) -> str:
    """Square center-crop, scale, rounded-corner alpha mask."""
    r = max(radius, 1)
    alpha = (
        f"if(gt(abs(X-W/2),W/2-{r})*gt(abs(Y-H/2),H/2-{r}),"
        f"if(lte(hypot({r}-(W/2-abs(X-W/2)),{r}-(H/2-abs(Y-H/2))),{r}),255,0),"
        f"255)"
    )
    return (f"[{label_in}]crop='min(iw,ih)':'min(iw,ih)',"
            f"scale={pip_px}:{pip_px},fps={fps},format=yuva420p,"
            f"geq=lum='lum(X,Y)':cb='cb(X,Y)':cr='cr(X,Y)':a='{alpha}'"
            f"[{label_out}]")


def _pip_position(corner: str, w: int, h: int, pip_px: int,
                  margin_frac: float) -> tuple[int, int]:
    m = int(w * margin_frac)
    x = m if "left" in corner else w - pip_px - m
    y = m if "top" in corner else h - pip_px - m
    return x, y


# ------------------------------------------------------------------ segments

def render_footage_segment(seg: FootageSegment, plan: RenderPlan,
                           inputs: ProjectInputs, voice: Path, out: Path,
                           cfg: RenderCfg,
                           on_progress: Callable[[float], None] | None = None
                           ) -> Path:
    w, h, fps = plan.width, plan.height, plan.fps
    dur = seg.duration
    screen_ss = seg.master_start + plan.screen_offset

    args: list[str] = ["-ss", f"{max(screen_ss, 0):.3f}", "-t", f"{dur:.3f}",
                       "-i", str(inputs.screen.path)]
    n_inputs = 1
    cam_idx = -1
    if seg.layout in ("camera-pip", "camera-full") and inputs.camera:
        cam_ss = seg.master_start + (plan.camera_offset or 0.0)
        args += ["-ss", f"{max(cam_ss, 0):.3f}", "-t", f"{dur:.3f}",
                 "-i", str(inputs.camera.path)]
        cam_idx = n_inputs
        n_inputs += 1
    args += ["-ss", f"{seg.master_start:.3f}", "-t", f"{dur:.3f}",
             "-i", str(voice)]
    voice_idx = n_inputs

    parts: list[str] = []
    if seg.layout == "camera-full" and cam_idx >= 0:
        parts.append(_camera_full_chain(f"{cam_idx}:v", "v", w, h, fps))
    elif seg.layout == "camera-pip" and cam_idx >= 0:
        pip_px = int(w * cfg.pip.size)
        radius = int(pip_px * cfg.pip.radius_frac)
        x, y = _pip_position(cfg.pip.corner, w, h, pip_px, cfg.pip.margin)
        parts.append(_screen_chain("0:v", "scr", w, h, fps, seg.zoom))
        parts.append(_camera_pip_chain(f"{cam_idx}:v", "cam", pip_px, radius, fps))
        parts.append(f"[scr][cam]overlay={x}:{y}:format=auto[v]")
    else:  # screen-only / screen-zoom
        parts.append(_screen_chain("0:v", "v", w, h, fps, seg.zoom))
    parts.append(f"[{voice_idx}:a]aresample=48000,pan=stereo|c0=c0|c1=c0[a]")

    args += ["-filter_complex", ";".join(parts),
             "-map", "[v]", "-map", "[a]",
             *_video_args(cfg), *AUDIO_ARGS,
             "-t", f"{dur:.3f}", str(out)]
    run_ffmpeg(args, duration_s=dur, on_progress=on_progress)
    return out


def render_card_segment(card: CardSegment, plan: RenderPlan, out: Path,
                        cfg: RenderCfg) -> Path:
    """Normalize a generated asset clip to canonical format + silent audio."""
    w, h, fps = plan.width, plan.height, plan.fps
    args = [
        "-i", str(card.asset),
        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
        "-filter_complex",
        f"[0:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=0x101014,setsar=1,fps={fps}[v]",
        "-map", "[v]", "-map", "1:a",
        *_video_args(cfg), *AUDIO_ARGS,
        "-t", f"{card.duration:.3f}", str(out),
    ]
    run_ffmpeg(args, duration_s=card.duration)
    return out


def concat_segments(files: list[Path], out: Path) -> Path:
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file {shlex.quote(str(f))}\n" for f in files))
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                "-movflags", "+faststart", str(out)])
    return out


# ------------------------------------------------------------------ final pass

def final_pass(concat: Path, out: Path, cfg: RenderCfg, *,
               duration: float,
               captions: Path | None = None,
               overlays: list[tuple[Insertion, Path]] | None = None,
               sfx: list[tuple[SFXCue, Path]] | None = None,
               loudnorm: str | None = None,
               on_progress: Callable[[float], None] | None = None) -> Path:
    """Burn captions, composite overlays, mix SFX, normalize loudness."""
    overlays = overlays or []
    sfx = sfx or []

    args: list[str] = ["-i", str(concat)]
    for _, path in overlays:
        args += ["-i", str(path)]
    for _, path in sfx:
        args += ["-i", str(path)]

    parts: list[str] = []
    vlabel = "0:v"
    for n, (ins, _) in enumerate(overlays):
        idx = 1 + n
        nxt = f"ov{n}"
        end = ins.t + ins.duration_s
        parts.append(
            f"[{idx}:v]setpts=PTS+{ins.t:.3f}/TB[ovs{n}];"
            f"[{vlabel}][ovs{n}]overlay=(W-w)/2:(H-h)/2:"
            f"enable='between(t,{ins.t:.3f},{end:.3f})'[{nxt}]")
        vlabel = nxt
    if captions is not None:
        # run from the captions dir and use a bare filename: ffmpeg's filter
        # option parser mangles quoted absolute paths.
        parts.append(f"[{vlabel}]ass={captions.name}[vf]")
        vlabel = "vf"

    alabel = "0:a"
    if sfx:
        mix_inputs = [f"[{alabel}]"]
        for n, (cue, _) in enumerate(sfx):
            idx = 1 + len(overlays) + n
            ms = int(cue.t * 1000)
            parts.append(f"[{idx}:a]adelay={ms}|{ms},"
                         f"volume={cue.gain_db}dB[sfx{n}]")
            mix_inputs.append(f"[sfx{n}]")
        parts.append("".join(mix_inputs)
                     + f"amix=inputs={len(mix_inputs)}:normalize=0:"
                       f"dropout_transition=0,alimiter=limit=-1dB[am]")
        alabel = "am"

    if loudnorm:
        parts.append(f"[{alabel}]{loudnorm}[anorm]")
        alabel = "anorm"

    if parts:
        args += ["-filter_complex", ";".join(parts)]
        args += ["-map", f"[{vlabel}]" if vlabel not in ("0:v",) else vlabel]
        args += ["-map", f"[{alabel}]" if alabel not in ("0:a",) else alabel]
        args += [*_video_args(cfg)]
        args += AUDIO_ARGS if alabel != "0:a" else ["-c:a", "copy"]
    else:
        args += ["-c", "copy"]
    # hard-cap output: delayed overlay/SFX inputs can make the muxer pad the
    # audio stream past the real timeline (seen with ProRes overlay inputs)
    args += ["-t", f"{duration:.3f}", "-movflags", "+faststart", str(out)]
    run_ffmpeg(args, duration_s=duration, on_progress=on_progress,
               cwd=captions.parent if captions is not None else None)
    return out
