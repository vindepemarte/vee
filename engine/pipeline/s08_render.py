"""S08 — Render the 16:9 YouTube master."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from ..context import PipelineContext
from ..models import Direction
from ..render import ffgraph
from ..render.captions import build_ass
from ..render.timeline import CardSegment, FootageSegment, build_plan

log = logging.getLogger("vee.render")

STAGE = "render"


def run(ctx: PipelineContext) -> None:
    inputs, edl = ctx.inputs, ctx.edl
    rcfg = ctx.cfg.render

    direction: Direction | None = None
    if ctx.paths.direction_json.exists():
        direction = ctx.direction

    card_assets, overlay_assets = _load_asset_index(ctx)
    plan = build_plan(inputs, edl, direction, rcfg.width, rcfg.height,
                      rcfg.fps, card_assets, overlay_assets)
    log.info("render: %d segments, edited duration %.1fs",
             len(plan.segments), plan.edited_duration)

    # 1) per-segment renders (bulk of the work: 0.05 → 0.75)
    seg_files: list[Path] = []
    total = max(plan.edited_duration, 0.001)
    done_dur = 0.0
    for seg in plan.segments:
        out = ctx.paths.segments / f"seg_{seg.idx:04d}.mp4"

        def seg_progress(f: float, _done=done_dur, _d=seg.duration) -> None:
            ctx.progress(STAGE, 0.05 + 0.70 * (_done + f * _d) / total,
                         f"rendering segment {seg.idx + 1}/{len(plan.segments)}")

        if isinstance(seg, FootageSegment):
            ffgraph.render_footage_segment(
                seg, plan, inputs, ctx.paths.voice_enhanced, out, rcfg,
                on_progress=seg_progress)
        else:
            ffgraph.render_card_segment(seg, plan, out, rcfg)
        seg_files.append(out)
        done_dur += seg.duration

    # 2) concat video + build the edited audio in one sample-accurate pass
    ctx.progress(STAGE, 0.76, "joining segments")
    concat = ctx.paths.work / "concat.mp4"
    ffgraph.concat_segments(seg_files, concat)

    ctx.progress(STAGE, 0.78, "building edited audio track")
    from ..render.audio_edit import build_edited_audio, events_from_plan
    edited_audio = build_edited_audio(
        ctx.paths.voice_enhanced, events_from_plan(plan),
        ctx.paths.work / "edited_audio.wav", ctx.paths.work)

    # 3) captions on the edited timeline
    captions: Path | None = None
    if ctx.cfg.captions.enabled:
        ctx.progress(STAGE, 0.80, "building captions")
        captions = build_ass(
            ctx.transcript, edl, ctx.paths.captions_ass,
            width=rcfg.width, height=rcfg.height,
            max_words=ctx.cfg.captions.max_words_per_line,
            max_duration=ctx.cfg.captions.max_line_duration_s,
            brand=_brand_captions(ctx),
            to_final=plan.to_final)

    # 4) final pass: captions + overlays + SFX + loudness re-normalization
    # (cutting silences raises integrated loudness, so normalize the EDITED
    # audio, not the source track)
    sfx_pairs = [(cue.model_copy(update={"t": plan.to_final(cue.t)}), path)
                 for cue, path in _resolve_sfx(ctx, direction)]
    ctx.progress(STAGE, 0.81, "re-measuring edited loudness")
    loudnorm = _edited_loudnorm(ctx, edited_audio)
    ctx.progress(STAGE, 0.82, "final pass (captions, overlays, sound)")
    ffgraph.final_pass(
        concat, ctx.paths.final_video, rcfg,
        duration=plan.edited_duration,
        audio=edited_audio,
        captions=captions,
        overlays=plan.overlays,
        sfx=sfx_pairs,
        loudnorm=loudnorm,
        on_progress=lambda f: ctx.progress(STAGE, 0.82 + 0.18 * f, "final pass"))

    # persist the plan summary for QC/deliver stages
    (ctx.paths.work / "render_plan.json").write_text(json.dumps({
        "edited_duration": plan.edited_duration,
        "segments": len(plan.segments),
        "fps": plan.fps, "width": plan.width, "height": plan.height,
        "card_events": plan.card_events,
    }, indent=2))
    log.info("render: wrote %s", ctx.paths.final_video)


def _edited_loudnorm(ctx: PipelineContext, audio: Path) -> str | None:
    from ..media import measure_loudness
    a = ctx.cfg.audio
    try:
        m = measure_loudness(audio)
    except Exception as e:
        log.warning("loudness re-measure failed (%s) — skipping normalization", e)
        return None
    return (f"loudnorm=I={a.target_lufs}:TP={a.true_peak}:LRA={a.lra}"
            f":measured_I={m['input_i']}:measured_TP={m['input_tp']}"
            f":measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}"
            f":offset={m['target_offset']}:linear=true")


def _load_asset_index(ctx: PipelineContext):
    """assets/index.json maps insertion index -> rendered asset file (S07)."""
    idx_file = ctx.paths.assets / "index.json"
    cards: dict[int, Path] = {}
    overlays: dict[int, Path] = {}
    if idx_file.exists():
        raw = json.loads(idx_file.read_text())
        for k, v in raw.get("cards", {}).items():
            cards[int(k)] = Path(v)
        for k, v in raw.get("overlays", {}).items():
            overlays[int(k)] = Path(v)
    return cards, overlays


def _resolve_sfx(ctx: PipelineContext, direction: Direction | None):
    if not direction:
        return []
    from ..assets_lib import resolve_sfx  # local import: optional in M1
    return resolve_sfx(direction.sfx)


def _brand_captions(ctx: PipelineContext) -> dict:
    try:
        from ..brand import load_brand
        return load_brand().get("captions", {})
    except Exception:
        return {}
