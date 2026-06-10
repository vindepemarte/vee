"""Pipeline runner: executes stages with checkpoints, review gate, retagging."""
from __future__ import annotations

import importlib
import logging
import traceback
from enum import StrEnum
from pathlib import Path

from .config import Config
from .context import PipelineContext
from .media import probe
from .progress import ProgressReporter
from .state import (
    STAGE_ORDER, TAG_DONE, TAG_FAILED, TAG_PROCESSING, TAG_REVIEW,
    TAG_UNDONE, TAG_UNDONE_REVIEW, folder_tag, mark_stage, project_base_name,
    retag, save_state, stage_done,
)

log = logging.getLogger("vee.runner")

STAGE_MODULES = {
    "ingest": "engine.pipeline.s01_ingest",
    "audio": "engine.pipeline.s02_audio",
    "transcribe": "engine.pipeline.s03_transcribe",
    "cuts": "engine.pipeline.s04_cuts",
    "scenes": "engine.pipeline.s05_scenes",
    "direct": "engine.pipeline.s06_direct",
    "assets": "engine.pipeline.s07_assets",
    "render": "engine.pipeline.s08_render",
    "shorts": "engine.pipeline.s09_shorts",
    "qc": "engine.pipeline.s10_qc",
    "deliver": "engine.pipeline.s11_deliver",
}

PLAN_APPROVED_FLAG = "plan_approved"


class RunOutcome(StrEnum):
    DONE = "done"
    PAUSED_FOR_REVIEW = "paused_for_review"
    FAILED = "failed"


class RunResult:
    def __init__(self, outcome: RunOutcome, root: Path, error: str | None = None):
        self.outcome = outcome
        self.root = root
        self.error = error


def compute_skips(cfg: Config) -> set[str]:
    skips: set[str] = set()
    if not cfg.direction.enabled:
        skips |= {"scenes", "direct", "assets"}
    if not cfg.shorts.enabled or not cfg.direction.enabled:
        skips.add("shorts")
    if not cfg.qc.enabled:
        skips.add("qc")
    return skips


def run_project(root: Path, cfg: Config,
                reporter: ProgressReporter | None = None) -> RunResult:
    tag = folder_tag(root)
    review = cfg.review_gate or tag in (TAG_UNDONE_REVIEW, TAG_REVIEW)

    if tag in (TAG_UNDONE, TAG_UNDONE_REVIEW):
        root = retag(root, TAG_PROCESSING)
    elif tag == TAG_REVIEW:
        approved = (root / "work" / PLAN_APPROVED_FLAG).exists()
        # If direct already ran, _review means "paused, waiting approval".
        # If direct has not run yet, the user pre-tagged the folder and wants
        # a normal run that pauses after the edit plan.
        if not approved and stage_done(root, "direct"):
            return RunResult(RunOutcome.PAUSED_FOR_REVIEW, root)
        root = retag(root, TAG_PROCESSING)
    elif tag in (TAG_DONE, TAG_FAILED):
        root = retag(root, TAG_PROCESSING)  # explicit re-run

    skips = compute_skips(cfg)
    name = project_base_name(root)
    reporter = reporter or ProgressReporter(name, skipped=skips)
    reporter.skipped |= skips

    ctx = PipelineContext(root, cfg, reporter)
    reporter.paths = ctx.paths
    ctx.state.review_requested = review
    _setup_file_log(ctx)
    _seed_footage_minutes(ctx, reporter)

    for stage in STAGE_ORDER:
        st = ctx.state.stages[stage]
        if st.status == "done":
            continue
        if stage in skips:
            mark_stage(ctx.paths, ctx.state, stage, "skipped")
            reporter.mark_skipped(stage)
            continue

        mark_stage(ctx.paths, ctx.state, stage, "running")
        reporter.stage_start(stage)
        log.info("[%s] stage %s starting", name, stage)
        try:
            mod = importlib.import_module(STAGE_MODULES[stage])
            mod.run(ctx)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            log.error("[%s] stage %s FAILED: %s\n%s", name, stage, err,
                      traceback.format_exc())
            mark_stage(ctx.paths, ctx.state, stage, "failed", error=err)
            _write_error_report(ctx, stage, err)
            failed_root = retag(root, TAG_FAILED)
            return RunResult(RunOutcome.FAILED, failed_root, error=err)

        mark_stage(ctx.paths, ctx.state, stage, "done")
        reporter.stage_finish(stage)
        log.info("[%s] stage %s done", name, stage)

        if (stage == "direct" and review
                and not (ctx.paths.work / PLAN_APPROVED_FLAG).exists()):
            review_root = retag(root, TAG_REVIEW)
            log.info("[%s] paused for review — edit plan at %s", name,
                     ctx.paths.edit_plan_md)
            return RunResult(RunOutcome.PAUSED_FOR_REVIEW, review_root)

    stale_error = ctx.paths.output / "error_report.md"
    if stale_error.exists():
        stale_error.unlink()
    save_state(ctx.paths, ctx.state)   # must happen BEFORE retag: paths go stale
    done_root = retag(root, TAG_DONE)
    log.info("[%s] pipeline complete -> %s", name, done_root)
    return RunResult(RunOutcome.DONE, done_root)


def approve_plan(root: Path) -> None:
    (root / "work").mkdir(exist_ok=True)
    (root / "work" / PLAN_APPROVED_FLAG).touch()


def _seed_footage_minutes(ctx: PipelineContext, reporter: ProgressReporter) -> None:
    try:
        if ctx.paths.inputs_json.exists():
            reporter.set_footage_minutes(ctx.inputs.screen.duration_s / 60)
        else:
            from .media import VIDEO_EXTS
            vids = [p for p in ctx.paths.root.iterdir()
                    if p.suffix.lower() in VIDEO_EXTS]
            if vids:
                reporter.set_footage_minutes(
                    max(probe(v)["duration_s"] for v in vids) / 60)
    except Exception:
        pass


def _write_error_report(ctx: PipelineContext, stage: str, err: str) -> None:
    try:
        ctx.paths.output.mkdir(exist_ok=True)
        (ctx.paths.output / "error_report.md").write_text(
            f"# Pipeline failed\n\n- stage: **{stage}**\n- error: `{err}`\n\n"
            f"Full log: `work/pipeline.log`\n\n"
            f"Fix the issue, then re-run with `vee resume` or rename the "
            f"folder back to `*_undone`.\n")
    except Exception:
        pass


def _setup_file_log(ctx: PipelineContext) -> None:
    root_logger = logging.getLogger("vee")
    target = str(ctx.paths.log_file)
    if any(isinstance(h, logging.FileHandler)
           and getattr(h, "baseFilename", "") == target
           for h in root_logger.handlers):
        return
    fh = logging.FileHandler(target)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s"))
    fh.setLevel(logging.DEBUG)
    root_logger.addHandler(fh)
