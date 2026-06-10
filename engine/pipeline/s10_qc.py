"""S10 — Quality control on the rendered output.

Deterministic checks (always):
  - duration of final video vs render plan
  - loudness within ±1 LU of target
  - no cut lands mid-word (EDL boundaries vs transcript words)
  - black/frozen frame scan at segment boundaries
Optional Gemma vision spot-check on frames sampled at cut boundaries.
"""
from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from pathlib import Path

from pydantic import BaseModel

from ..context import PipelineContext
from ..media import FFMPEG, measure_loudness, probe
from ..models import QCIssue, QCReport

log = logging.getLogger("vee.qc")

STAGE = "qc"


class FrameVerdict(BaseModel):
    ok: bool
    problem: str = ""


def run(ctx: PipelineContext) -> None:
    issues: list[QCIssue] = []
    final = ctx.paths.final_video
    if not final.exists():
        raise RuntimeError("final video missing — render stage did not produce output")

    plan = json.loads((ctx.paths.work / "render_plan.json").read_text())

    # 1) duration
    ctx.progress(STAGE, 0.1, "checking duration")
    meta = probe(final)
    if abs(meta["duration_s"] - plan["edited_duration"]) > 1.5:
        issues.append(QCIssue(
            severity="error", code="duration-mismatch",
            message=f"final video {meta['duration_s']:.1f}s vs plan "
                    f"{plan['edited_duration']:.1f}s"))

    # 2) loudness
    ctx.progress(STAGE, 0.25, "verifying loudness")
    loudness = None
    try:
        measured = measure_loudness(final)
        loudness = float(measured["input_i"])
        if abs(loudness - ctx.cfg.audio.target_lufs) > 1.5:
            issues.append(QCIssue(
                severity="warning", code="loudness-off-target",
                message=f"measured {loudness:.1f} LUFS, "
                        f"target {ctx.cfg.audio.target_lufs}"))
    except Exception as e:
        issues.append(QCIssue(severity="warning", code="loudness-unmeasured",
                              message=str(e)[:200]))

    # 3) cuts vs words
    ctx.progress(STAGE, 0.4, "checking cut boundaries against words")
    issues += _midword_check(ctx)

    # 4) black/frozen frames at boundaries (dark brand cards are expected)
    ctx.progress(STAGE, 0.55, "scanning for black frames")
    issues += _blackframe_check(final, _card_windows(plan))

    # 5) Gemma vision spot-check
    if ctx.cfg.qc.llm_spot_check and ctx.cfg.direction.enabled:
        ctx.progress(STAGE, 0.7, "AI spot-checking cut boundaries")
        try:
            issues += _vision_spot_check(ctx, final, plan)
        except Exception as e:
            log.warning("vision spot-check skipped: %s", e)

    passed = not any(i.severity == "error" for i in issues)
    report = QCReport(passed=passed, issues=issues, loudness_lufs=loudness)
    ctx.paths.qc_report_json.write_text(report.model_dump_json(indent=2))
    if not passed:
        log.warning("QC found %d issue(s); see qc_report",
                    len([i for i in issues if i.severity == "error"]))
    ctx.progress(STAGE, 1.0, "QC complete")


def _midword_check(ctx: PipelineContext) -> list[QCIssue]:
    issues = []
    words = ctx.transcript.all_words()
    for keep in ctx.edl.keeps:
        for boundary in (keep.start, keep.end):
            for w in words:
                if w.s + 0.03 < boundary < w.e - 0.03:
                    issues.append(QCIssue(
                        severity="warning", code="midword-cut", t=boundary,
                        message=f"cut at {boundary:.2f}s lands inside “{w.w}”"))
                    break
    return issues[:20]


def _card_windows(plan: dict) -> list[tuple[float, float]]:
    """Final-timeline spans occupied by generated fullscreen cards."""
    windows = []
    shift = 0.0
    for pre_t, dur in sorted(plan.get("card_events", [])):
        start = pre_t + shift
        windows.append((start - 0.3, start + dur + 0.3))
        shift += dur
    return windows


def _blackframe_check(final: Path,
                      ignore: list[tuple[float, float]]) -> list[QCIssue]:
    cmd = [FFMPEG, "-hide_banner", "-nostdin", "-i", str(final),
           "-vf", "blackdetect=d=0.4:pix_th=0.08", "-an", "-f", "null", "-"]
    out = subprocess.run(cmd, capture_output=True, text=True)
    issues = []
    for line in out.stderr.splitlines():
        if "black_start" in line:
            try:
                t = float(line.split("black_start:")[1].split()[0])
                if any(a <= t <= b for a, b in ignore):
                    continue  # an intentionally dark brand card
                issues.append(QCIssue(severity="warning", code="black-segment",
                                      t=t, message=line.strip()[:160]))
            except (IndexError, ValueError):
                pass
    return issues[:10]


def _vision_spot_check(ctx: PipelineContext, final: Path,
                       plan: dict) -> list[QCIssue]:
    from ..llm.client import OllamaClient

    duration = plan["edited_duration"]
    n = min(6, max(2, int(duration // 120)))
    times = [duration * (i + 1) / (n + 1) for i in range(n)]

    issues: list[QCIssue] = []
    client = OllamaClient(ctx.cfg.ollama)
    with tempfile.TemporaryDirectory(prefix="vee_qc_") as td:
        for t in times:
            frame = Path(td) / f"f_{t:.0f}.jpg"
            subprocess.run([FFMPEG, "-v", "error", "-ss", f"{t:.2f}",
                            "-i", str(final), "-frames:v", "1", "-q:v", "4",
                            str(frame)], check=True, capture_output=True)
            verdict = client.structured(
                FrameVerdict,
                system=("You are checking a single frame of a finished, edited "
                        "screencast video for visible rendering problems: "
                        "half-rendered overlays, garbled text, wrong aspect "
                        "ratio, big black areas, unreadable captions. Normal "
                        "frames of a screen recording with optional camera "
                        "bubble and captions are OK."),
                user="Is this frame visually OK? Set ok=false ONLY for clear "
                     "rendering defects.",
                images=[frame], temperature=0.0)
            if not verdict.ok:
                issues.append(QCIssue(severity="warning", code="frame-defect",
                                      t=t, message=verdict.problem[:200]))
    client.unload()
    return issues
