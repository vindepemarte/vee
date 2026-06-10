"""Per-project pipeline state: checkpoints, resumability, folder tags."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

STAGE_ORDER = [
    "ingest", "audio", "transcribe", "cuts", "scenes",
    "direct", "assets", "render", "shorts", "qc", "deliver",
]

# Human-readable stage names shown in the dashboard / CLI progress bar.
STAGE_LABELS = {
    "ingest": "Analyzing footage & syncing tracks",
    "audio": "Enhancing voice audio",
    "transcribe": "Transcribing audio",
    "cuts": "Cutting silences & retakes",
    "scenes": "Understanding the screen content",
    "direct": "Directing the edit (AI brain)",
    "assets": "Generating slides & graphics",
    "render": "Rendering YouTube video",
    "shorts": "Rendering short-form clips",
    "qc": "Quality-checking the result",
    "deliver": "Writing deliverables",
}

# Relative weight of each stage in overall progress (rough prior; the ETA
# engine refines with measured throughput, see progress.py).
STAGE_WEIGHTS = {
    "ingest": 2, "audio": 8, "transcribe": 14, "cuts": 6, "scenes": 8,
    "direct": 8, "assets": 9, "render": 28, "shorts": 8, "qc": 6, "deliver": 3,
}

StageStatus = Literal["pending", "running", "done", "failed", "skipped"]

# Folder tags — the user-facing contract.
TAG_UNDONE = "_undone"
TAG_UNDONE_REVIEW = "_undone_review"
TAG_PROCESSING = "_processing"
TAG_REVIEW = "_review"
TAG_DONE = "_done"
TAG_FAILED = "_failed"
ALL_TAGS = [TAG_UNDONE_REVIEW, TAG_PROCESSING, TAG_UNDONE, TAG_REVIEW, TAG_DONE, TAG_FAILED]


class StageState(BaseModel):
    status: StageStatus = "pending"
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None


class ProjectState(BaseModel):
    version: int = 1
    project_name: str = ""
    review_requested: bool = False
    stages: dict[str, StageState] = Field(
        default_factory=lambda: {s: StageState() for s in STAGE_ORDER}
    )

    @property
    def failed(self) -> bool:
        return any(s.status == "failed" for s in self.stages.values())

    def next_stage(self) -> str | None:
        for name in STAGE_ORDER:
            if self.stages[name].status in ("pending", "failed", "running"):
                return name
        return None


class ProjectPaths:
    """Resolved locations inside a project folder."""

    def __init__(self, root: Path):
        self.root = root
        self.work = root / "work"
        self.output = root / "output"
        self.assets = self.work / "assets"
        self.segments = self.work / "segments"
        self.state_file = self.work / "state.json"
        self.log_file = self.work / "pipeline.log"

    def ensure(self) -> None:
        for d in (self.work, self.output, self.assets, self.segments):
            d.mkdir(parents=True, exist_ok=True)

    # -- artifacts
    @property
    def voice_enhanced(self) -> Path: return self.work / "voice_enhanced.wav"
    @property
    def transcript_json(self) -> Path: return self.work / "transcript.json"
    @property
    def takes_packed(self) -> Path: return self.work / "takes_packed.md"
    @property
    def edl_json(self) -> Path: return self.work / "edl.json"
    @property
    def inputs_json(self) -> Path: return self.work / "inputs.json"
    @property
    def scenes_json(self) -> Path: return self.work / "scenes.json"
    @property
    def direction_json(self) -> Path: return self.work / "direction.json"
    @property
    def edit_plan_md(self) -> Path: return self.output / "edit_plan.md"
    @property
    def final_video(self) -> Path: return self.output / "final_youtube.mp4"
    @property
    def shorts_dir(self) -> Path: return self.output / "shorts"
    @property
    def captions_ass(self) -> Path: return self.work / "captions.ass"
    @property
    def qc_report_json(self) -> Path: return self.work / "qc_report.json"


def load_state(paths: ProjectPaths) -> ProjectState:
    if paths.state_file.exists():
        try:
            return ProjectState.model_validate_json(paths.state_file.read_text())
        except Exception:
            pass  # corrupt state -> start fresh; artifacts may still allow skipping
    return ProjectState(project_name=project_base_name(paths.root))


def save_state(paths: ProjectPaths, state: ProjectState) -> None:
    paths.work.mkdir(parents=True, exist_ok=True)
    tmp = paths.state_file.with_suffix(".json.tmp")
    tmp.write_text(state.model_dump_json(indent=2))
    os.replace(tmp, paths.state_file)


def mark_stage(paths: ProjectPaths, state: ProjectState, stage: str,
               status: StageStatus, error: str | None = None) -> None:
    st = state.stages[stage]
    st.status = status
    if status == "running":
        st.started_at = time.time()
        st.error = None
    elif status in ("done", "failed", "skipped"):
        st.finished_at = time.time()
        st.error = error
    save_state(paths, state)


def stage_status(root: Path, stage: str) -> StageStatus | None:
    """Best-effort status lookup without creating project directories."""
    try:
        raw = json.loads((root / "work" / "state.json").read_text())
        status = raw.get("stages", {}).get(stage, {}).get("status")
        if status in ("pending", "running", "done", "failed", "skipped"):
            return status
        return None
    except Exception:
        return None


def stage_done(root: Path, stage: str) -> bool:
    return stage_status(root, stage) == "done"


# ---------------------------------------------------------------- folder tags

def project_base_name(root: Path) -> str:
    name = root.name
    for tag in ALL_TAGS:
        if name.endswith(tag):
            return name[: -len(tag)]
    return name


def folder_tag(root: Path) -> str | None:
    for tag in ALL_TAGS:
        if root.name.endswith(tag):
            return tag
    return None


def retag(root: Path, new_tag: str) -> Path:
    """Rename the project folder to carry `new_tag`. Returns the new path."""
    target = root.parent / (project_base_name(root) + new_tag)
    if target == root:
        return root
    os.replace(root, target)
    return target
