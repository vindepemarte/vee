"""S11 — Deliverables: edited transcript markdown, metadata, QC summary."""
from __future__ import annotations

import logging
from datetime import timedelta

from ..context import PipelineContext
from ..models import Direction, QCReport
from ..render.timeline import master_to_edited

log = logging.getLogger("vee.deliver")

STAGE = "deliver"


def _ts(seconds: float) -> str:
    td = timedelta(seconds=max(int(seconds), 0))
    h, rem = divmod(td.seconds + td.days * 86400, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _card_shift(ctx: PipelineContext):
    """Final-timeline shift from fullscreen cards (see render_plan.json)."""
    import json
    events: list[list[float]] = []
    plan_file = ctx.paths.work / "render_plan.json"
    if plan_file.exists():
        events = json.loads(plan_file.read_text()).get("card_events", [])

    def to_final(t: float) -> float:
        return t + sum(d for ct, d in events if ct <= t + 1e-6)
    return to_final


def run(ctx: PipelineContext) -> None:
    ctx.progress(STAGE, 0.2, "writing edited transcript")
    direction: Direction | None = None
    if ctx.paths.direction_json.exists():
        direction = ctx.direction
    _write_transcript_md(ctx, direction)

    ctx.progress(STAGE, 0.6, "writing metadata")
    _write_metadata_md(ctx, direction)

    if ctx.paths.qc_report_json.exists():
        report = QCReport.model_validate_json(ctx.paths.qc_report_json.read_text())
        _write_qc_md(ctx, report)
    log.info("deliver: outputs written to %s", ctx.paths.output)


def _write_transcript_md(ctx: PipelineContext, direction: Direction | None) -> None:
    t, edl = ctx.transcript, ctx.edl
    name = ctx.state.project_name or ctx.paths.root.name
    lines = [
        f"# {name} — edited transcript",
        "",
        f"- Source duration: {_ts(edl.source_duration_s)}",
        f"- Edited duration: {_ts(edl.edited_duration_s)}"
        f" ({edl.source_duration_s - edl.edited_duration_s:.0f}s removed,"
        f" {len(edl.cuts)} cuts)",
        "",
    ]

    to_final = _card_shift(ctx)
    if direction and direction.chapters:
        lines += ["## Chapters", ""]
        for ch in direction.chapters:
            lines.append(f"- **{_ts(to_final(ch.t))}** {ch.title}")
        lines.append("")

    lines += ["## Transcript (edited timeline)", ""]
    layout_at = _layout_lookup(direction)
    last_layout = None
    for seg in t.segments:
        start = master_to_edited((seg.s + seg.e) / 2, edl)
        if start is None:
            continue
        start = to_final(start)
        layout = layout_at(seg.s)
        if layout and layout != last_layout:
            lines.append(f"\n> **[layout → {layout}]**\n")
            last_layout = layout
        lines.append(f"**[{_ts(start)}]** {seg.text}")
    lines.append("")

    if edl.cuts:
        lines += ["## Removed segments", ""]
        for c in edl.cuts:
            lines.append(f"- `{_ts(c.start)}–{_ts(c.end)}` (source) — "
                         f"{c.reason.value}: {c.detail}"[:200])
        lines.append("")

    if direction and direction.insertions:
        lines += ["## Generated visuals", ""]
        for ins in direction.insertions:
            title = ins.content.get("title") or ins.content.get("text", "")
            lines.append(f"- **{_ts(ins.t)}** {ins.kind} ({ins.mode}) — {title[:90]}")
        lines.append("")

    (ctx.paths.output / "edited_transcribed_video.md").write_text("\n".join(lines))


def _write_metadata_md(ctx: PipelineContext, direction: Direction | None) -> None:
    name = ctx.state.project_name or ctx.paths.root.name
    md = direction.metadata if direction else None
    lines = [f"# YouTube metadata — {name}", ""]
    lines += ["## Title", "", (md.title if md and md.title else name), ""]
    lines += ["## Description", "",
              (md.description if md and md.description else "(generated description pending)"), ""]
    if direction and direction.chapters:
        to_final = _card_shift(ctx)
        lines += ["### Chapters (paste into description)", ""]
        chapters = direction.chapters
        if not chapters or to_final(chapters[0].t) > 0.01:
            lines.append("00:00 Intro")
        for ch in chapters:
            lines.append(f"{_ts(to_final(ch.t))} {ch.title}")
        lines.append("")
    if md and md.tags:
        lines += ["## Tags", "", ", ".join(md.tags), ""]
    (ctx.paths.output / "metadata.md").write_text("\n".join(lines))


def _write_qc_md(ctx: PipelineContext, report: QCReport) -> None:
    lines = ["# QC report", "",
             f"Result: {'✅ passed' if report.passed else '⚠️ issues found'}",
             f"Loudness: {report.loudness_lufs:.1f} LUFS" if report.loudness_lufs
             else "Loudness: n/a",
             f"Fix iterations: {report.iterations}", ""]
    for issue in report.issues:
        t = f" @ {_ts(issue.t)}" if issue.t is not None else ""
        lines.append(f"- [{issue.severity}] {issue.code}{t}: {issue.message}")
    (ctx.paths.output / "qc_report.md").write_text("\n".join(lines) + "\n")


def _layout_lookup(direction: Direction | None):
    spans = direction.layouts if direction else []

    def at(master_t: float) -> str | None:
        for ls in spans:
            if ls.start <= master_t < ls.end:
                return ls.layout
        return None
    return at
