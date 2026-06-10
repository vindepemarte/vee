"""S09 — Vertical 9:16 short-form clips from the direction's highlight picks.

Layouts:
  with camera : square camera on top, screen fitted below, brand background
  screen only : blurred-fill screen background with fit-width screen centered
Hook text is shown for the first seconds; captions are big and bottom-anchored.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pysubs2

from ..brand import load_brand
from ..context import PipelineContext
from ..media import run_ffmpeg
from ..models import EDL, KeepSegment
from ..render import ffgraph
from ..render.captions import build_ass, caption_style

log = logging.getLogger("vee.shorts")

STAGE = "shorts"

W, H = 1080, 1920


def run(ctx: PipelineContext) -> None:
    if not ctx.paths.direction_json.exists():
        log.info("shorts: no direction — skipping")
        return
    picks = ctx.direction.shorts
    if not picks:
        log.info("shorts: no suitable highlights picked")
        return

    ctx.paths.shorts_dir.mkdir(parents=True, exist_ok=True)
    for n, pick in enumerate(picks):
        base = n / len(picks)
        span = 1 / len(picks)
        ctx.progress(STAGE, base, f"rendering short {n + 1}/{len(picks)}")
        try:
            _render_short(ctx, pick, n,
                          lambda f, b=base, s=span: ctx.progress(
                              STAGE, b + f * s, f"short {n + 1}/{len(picks)}"))
        except Exception as e:
            log.warning("short %d failed: %s", n + 1, e)
    log.info("shorts: done -> %s", ctx.paths.shorts_dir)


def _mini_edl(ctx: PipelineContext, start: float, end: float) -> EDL:
    """Intersect the main EDL keeps with [start, end] (master timebase),
    keeping boundaries on the frame grid (A/V sync)."""
    fps = round(ctx.cfg.render.fps or ctx.inputs.screen.fps or 30.0, 3)
    keeps = []
    for k in ctx.edl.keeps:
        a = round(max(k.start, start) * fps) / fps
        b = round(min(k.end, end) * fps) / fps
        if b - a > 0.05:
            keeps.append(KeepSegment(id=len(keeps), start=a, end=b))
    return EDL(keeps=keeps, cuts=[], source_duration_s=ctx.edl.source_duration_s,
               edited_duration_s=sum(k.duration for k in keeps))


def _render_short(ctx: PipelineContext, pick, n: int, on_progress) -> None:
    inputs = ctx.inputs
    rcfg = ctx.cfg.render
    edl = _mini_edl(ctx, pick.start, pick.end)
    if not edl.keeps:
        return
    fps = rcfg.fps or inputs.screen.fps or 30.0

    seg_files: list[Path] = []
    total = edl.edited_duration_s
    done = 0.0
    for i, keep in enumerate(edl.keeps):
        out = ctx.paths.segments / f"short{n}_seg{i:03d}.mp4"
        _render_vertical_segment(ctx, keep, out, fps)
        seg_files.append(out)
        done += keep.duration
        on_progress(0.7 * done / max(total, 0.01))

    concat = ctx.paths.work / f"short{n}_concat.mp4"
    ffgraph.concat_segments(seg_files, concat)

    from ..render.audio_edit import build_edited_audio
    clip_audio = build_edited_audio(
        ctx.paths.voice_enhanced,
        [("trim", k.start, k.end) for k in edl.keeps],
        ctx.paths.work / f"short{n}_audio.wav", ctx.paths.work)

    captions = _short_captions(ctx, edl, n, pick.hook)
    final = ctx.paths.shorts_dir / f"clip_{n + 1:02d}.mp4"
    ln = None
    try:
        from ..pipeline.s08_render import _edited_loudnorm
        ln = _edited_loudnorm(ctx, clip_audio)
    except Exception:
        pass
    ffgraph.final_pass(concat, final, rcfg, duration=total,
                       audio=clip_audio, captions=captions, loudnorm=ln,
                       on_progress=lambda f: on_progress(0.75 + 0.25 * f))


def _render_vertical_segment(ctx: PipelineContext, keep: KeepSegment,
                             out: Path, fps: float) -> None:
    inputs = ctx.inputs
    sync = inputs.sync
    dur = keep.duration
    frames = max(int(round(dur * fps)), 1)
    bg = load_brand()["colors"]["background"].lstrip("#")

    screen_ss = keep.start + sync.screen_s
    args: list[str] = ["-ss", f"{max(screen_ss, 0):.3f}",
                       "-t", f"{dur + 0.5:.3f}", "-i", str(inputs.screen.path)]
    has_cam = inputs.camera is not None
    if has_cam:
        cam_ss = keep.start + (sync.camera_s or 0.0)
        args += ["-ss", f"{max(cam_ss, 0):.3f}", "-t", f"{dur + 0.5:.3f}",
                 "-i", str(inputs.camera.path)]

    if has_cam:
        # camera square on top (1080x1080), screen fitted in the lower 840px
        flt = (
            f"[1:v]crop='min(iw,ih)':'min(iw,ih)',scale={W}:{W},fps={fps}[cam];"
            f"[0:v]scale={W}:{H - W}:force_original_aspect_ratio=decrease,"
            f"pad={W}:{H - W}:(ow-iw)/2:(oh-ih)/2:color=0x{bg},fps={fps}[scr];"
            f"[cam][scr]vstack=inputs=2,setsar=1[v]"
        )
    else:
        # blurred fill + fit-width screen centered
        flt = (
            f"[0:v]split=2[a][b];"
            f"[a]scale={W}:{H}:force_original_aspect_ratio=increase,"
            f"crop={W}:{H},gblur=sigma=28,eq=brightness=-0.12,fps={fps}[bg];"
            f"[b]scale={W}:-2,fps={fps}[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1[v]"
        )

    args += ["-filter_complex", flt, "-map", "[v]", "-an",
             "-c:v", ctx.cfg.render.encoder, "-b:v", "8M",
             "-pix_fmt", "yuv420p", *(["-allow_sw", "1"]
                                      if ctx.cfg.render.encoder == "h264_videotoolbox" else []),
             "-frames:v", str(frames), str(out)]
    run_ffmpeg(args, duration_s=dur)


def _short_captions(ctx: PipelineContext, edl: EDL, n: int,
                    hook: str) -> Path:
    out = ctx.paths.work / f"short{n}_captions.ass"
    brand = load_brand()
    build_ass(ctx.transcript, edl, out, width=W, height=H,
              max_words=4, max_duration=3.0, shorts=True,
              brand=brand.get("captions", {}))
    if hook:
        subs = pysubs2.load(str(out))
        hook_style = caption_style(W, H, shorts=True,
                                   brand=brand.get("captions", {}))
        hook_style.alignment = pysubs2.Alignment.TOP_CENTER
        hook_style.marginv = 140
        hook_style.fontsize = int(hook_style.fontsize * 0.85)
        hook_style.primarycolor = pysubs2.Color(255, 224, 80)
        subs.styles["Hook"] = hook_style
        subs.events.append(pysubs2.SSAEvent(
            start=0, end=min(3500, int(edl.edited_duration_s * 1000)),
            style="Hook", text=hook.upper()))
        subs.save(str(out))
    return out
