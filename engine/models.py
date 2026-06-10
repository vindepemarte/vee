"""Pydantic schemas shared across the pipeline.

Timebase convention: every timestamp in EDL/Transcript/Direction is in the
MASTER timebase — the timeline of the master audio track (voice.mp3 if
provided, otherwise the screen recording's audio). `SyncOffsets` maps master
time into each source video's own timeline: source_t = master_t + offset.
"""
from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------- media / ingest

class MediaRole(StrEnum):
    SCREEN = "screen"
    CAMERA = "camera"
    VOICE = "voice"


class MediaInfo(BaseModel):
    path: Path
    role: MediaRole
    duration_s: float
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    has_audio: bool = False
    audio_sample_rate: int | None = None


class SyncOffsets(BaseModel):
    """source_t = master_t + offset_s for each source."""
    master: MediaRole
    screen_s: float = 0.0
    camera_s: float | None = None  # None when no camera track exists
    confidence: float = 1.0        # peak correlation strength, 0..1


class ProjectInputs(BaseModel):
    screen: MediaInfo
    camera: MediaInfo | None = None
    voice: MediaInfo | None = None
    notes: str | None = None
    sync: SyncOffsets


# ---------------------------------------------------------------- transcript

class Word(BaseModel):
    w: str
    s: float
    e: float


class TranscriptSegment(BaseModel):
    s: float
    e: float
    text: str
    words: list[Word] = Field(default_factory=list)


class Transcript(BaseModel):
    language: str = "en"
    duration_s: float
    segments: list[TranscriptSegment]

    def all_words(self) -> list[Word]:
        return [w for seg in self.segments for w in seg.words]


# ---------------------------------------------------------------- EDL (cuts)

class CutReason(StrEnum):
    SILENCE = "silence"
    REPETITION = "repetition"
    FALSE_START = "false_start"
    FILLER = "filler"
    LLM = "llm_decision"


class KeepSegment(BaseModel):
    """A span of the master timeline kept in the final edit."""
    id: int
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


class CutSpan(BaseModel):
    start: float
    end: float
    reason: CutReason
    detail: str = ""


class EDL(BaseModel):
    keeps: list[KeepSegment]
    cuts: list[CutSpan] = Field(default_factory=list)
    source_duration_s: float
    edited_duration_s: float


# ---------------------------------------------------------------- scenes

SceneLabel = Literal[
    "code-editor", "terminal", "browser", "slides",
    "design-tool", "static", "talking-only", "other",
]


class Scene(BaseModel):
    id: int
    start: float
    end: float
    label: SceneLabel = "other"
    description: str = ""


class SceneList(BaseModel):
    scenes: list[Scene]


# ---------------------------------------------------------------- direction

LayoutKind = Literal["camera-full", "camera-pip", "screen-only", "screen-zoom"]


class LayoutSpan(BaseModel):
    start: float
    end: float
    layout: LayoutKind
    # normalized zoom region (x, y, w, h) for screen-zoom
    zoom: tuple[float, float, float, float] | None = None


class Insertion(BaseModel):
    kind: Literal["title-card", "chapter-card", "callout", "slide", "lower-third", "end-card"]
    template: str
    t: float                  # insertion time on the EDITED timeline
    duration_s: float
    content: dict[str, str] = Field(default_factory=dict)
    # overlay = composited on top of footage; fullscreen = replaces footage
    mode: Literal["overlay", "fullscreen"] = "overlay"


class SFXCue(BaseModel):
    t: float                  # edited timeline
    name: str
    gain_db: float = -12.0


class Chapter(BaseModel):
    t: float                  # edited timeline
    title: str


class ShortPick(BaseModel):
    start: float              # master timebase (pre-edit)
    end: float
    hook: str


class VideoMetadata(BaseModel):
    title: str = ""
    description: str = ""
    tags: list[str] = Field(default_factory=list)


class Direction(BaseModel):
    layouts: list[LayoutSpan]
    insertions: list[Insertion] = Field(default_factory=list)
    sfx: list[SFXCue] = Field(default_factory=list)
    chapters: list[Chapter] = Field(default_factory=list)
    shorts: list[ShortPick] = Field(default_factory=list)
    metadata: VideoMetadata = Field(default_factory=VideoMetadata)


# ---------------------------------------------------------------- QC

class QCIssue(BaseModel):
    severity: Literal["error", "warning"]
    code: str
    message: str
    t: float | None = None


class QCReport(BaseModel):
    passed: bool
    issues: list[QCIssue] = Field(default_factory=list)
    loudness_lufs: float | None = None
    iterations: int = 0
