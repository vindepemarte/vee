"""Progress reporting + ETA estimation.

Every pipeline stage reports fractional progress through a `ProgressReporter`.
Events fan out to subscribers (CLI bar, web SSE) and are also persisted to
`work/progress.json` so the dashboard can show state even after reconnecting.

ETA model: historical per-stage throughput (seconds of processing per minute
of source footage) is persisted in ~/.vee/stage_stats.json (EWMA). For the
current run we blend: elapsed time of finished stages (known), live progress
of the running stage, and historical predictions for stages not yet started.
On the very first run sensible default rates are used.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable

from .config import USER_STATE_DIR
from .state import STAGE_LABELS, STAGE_ORDER, STAGE_WEIGHTS, ProjectPaths

STATS_FILE = USER_STATE_DIR / "stage_stats.json"

# Per-stage prediction model: wall_s = OVERHEAD + rate * footage_minutes.
# Overheads are fixed costs that do NOT scale with video length (model
# loading, the single direction LLM call, asset renders). Without them a
# short test clip poisons the learned rates and ETAs explode on long videos.
STAGE_OVERHEAD = {
    "ingest": 5.0, "audio": 25.0, "transcribe": 60.0, "cuts": 35.0,
    "scenes": 40.0, "direct": 300.0, "assets": 90.0, "render": 30.0,
    "shorts": 30.0, "qc": 45.0, "deliver": 1.0,
}
# Marginal cost: extra seconds per minute of source footage.
DEFAULT_RATES = {
    "ingest": 1.0, "audio": 7.0, "transcribe": 22.0, "cuts": 1.0,
    "scenes": 4.0, "direct": 4.0, "assets": 1.0, "render": 25.0,
    "shorts": 3.0, "qc": 2.0, "deliver": 0.1,
}
EWMA_ALPHA = 0.4
MIN_LEARN_MINUTES = 2.0   # don't learn rates from tiny clips


@dataclass
class ProgressEvent:
    project: str
    stage: str
    stage_label: str
    stage_frac: float          # 0..1 within current stage
    overall_frac: float        # 0..1 across the whole pipeline
    eta_s: float | None        # estimated seconds remaining, None if unknown
    message: str = ""
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


class StageStats:
    """Persisted EWMA of per-stage processing rates."""

    def __init__(self) -> None:
        self.rates: dict[str, float] = dict(DEFAULT_RATES)
        self._load()

    def _load(self) -> None:
        try:
            if STATS_FILE.exists():
                saved = json.loads(STATS_FILE.read_text())
                for k, v in saved.items():
                    if k in self.rates and isinstance(v, (int, float)) and v > 0:
                        self.rates[k] = float(v)
        except Exception:
            pass

    def record(self, stage: str, wall_s: float, footage_min: float) -> None:
        if footage_min < MIN_LEARN_MINUTES or wall_s <= 0:
            return  # fixed overhead dominates tiny clips — nothing to learn
        marginal = max(wall_s - STAGE_OVERHEAD.get(stage, 0.0), 0.0)
        rate = marginal / footage_min
        prev = self.rates.get(stage, rate)
        self.rates[stage] = EWMA_ALPHA * rate + (1 - EWMA_ALPHA) * prev
        try:
            STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = STATS_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.rates, indent=2))
            os.replace(tmp, STATS_FILE)
        except Exception:
            pass

    def predict(self, stage: str, footage_min: float) -> float:
        return (STAGE_OVERHEAD.get(stage, 10.0)
                + self.rates.get(stage, 5.0) * max(footage_min, 0.1))


Subscriber = Callable[[ProgressEvent], None]


class ProgressReporter:
    def __init__(self, project: str, paths: ProjectPaths | None = None,
                 footage_min: float = 0.0, skipped: set[str] | None = None):
        self.project = project
        self.paths = paths
        self.footage_min = footage_min
        self.skipped = skipped or set()
        self.stats = StageStats()
        self._subs: list[Subscriber] = []
        self._lock = threading.Lock()
        self._stage_started: dict[str, float] = {}
        self._stage_elapsed: dict[str, float] = {}   # finished stages
        self._current: tuple[str, float] | None = None  # (stage, frac)
        self.last_event: ProgressEvent | None = None

    # -- wiring
    def subscribe(self, fn: Subscriber) -> None:
        self._subs.append(fn)

    def set_footage_minutes(self, minutes: float) -> None:
        self.footage_min = minutes

    def mark_skipped(self, stage: str) -> None:
        self.skipped.add(stage)

    # -- stage lifecycle
    def stage_start(self, stage: str) -> None:
        self._stage_started[stage] = time.time()
        self.update(stage, 0.0, "starting")

    def stage_finish(self, stage: str) -> None:
        started = self._stage_started.get(stage)
        if started is not None:
            wall = time.time() - started
            self._stage_elapsed[stage] = wall
            self.stats.record(stage, wall, self.footage_min)
        self.update(stage, 1.0, "done")

    def update(self, stage: str, frac: float, message: str = "") -> None:
        frac = min(max(frac, 0.0), 1.0)
        with self._lock:
            self._current = (stage, frac)
            ev = ProgressEvent(
                project=self.project,
                stage=stage,
                stage_label=STAGE_LABELS.get(stage, stage),
                stage_frac=frac,
                overall_frac=self._overall(stage, frac),
                eta_s=self._eta(stage, frac),
                message=message,
            )
            self.last_event = ev
        self._persist(ev)
        for fn in list(self._subs):
            try:
                fn(ev)
            except Exception:
                pass

    # -- math
    def _active_stages(self) -> list[str]:
        return [s for s in STAGE_ORDER if s not in self.skipped]

    def _overall(self, stage: str, frac: float) -> float:
        stages = self._active_stages()
        total = sum(STAGE_WEIGHTS[s] for s in stages)
        done = 0.0
        for s in stages:
            if s == stage:
                done += STAGE_WEIGHTS[s] * frac
                break
            done += STAGE_WEIGHTS[s]
        return done / total if total else 0.0

    def _eta(self, stage: str, frac: float) -> float | None:
        if self.footage_min <= 0:
            return None
        stages = self._active_stages()
        remaining = 0.0
        reached = False
        for s in stages:
            if s == stage:
                reached = True
                started = self._stage_started.get(s)
                pred = self.stats.predict(s, self.footage_min)
                if started and frac > 0.02:
                    elapsed = time.time() - started
                    live = elapsed / frac  # projected total from live throughput
                    blend = 0.7 * live + 0.3 * pred if frac < 0.5 else live
                    remaining += max(blend - elapsed, 0.0)
                else:
                    remaining += pred * (1 - frac)
            elif reached:
                remaining += self.stats.predict(s, self.footage_min)
        return remaining

    def _persist(self, ev: ProgressEvent) -> None:
        if not self.paths:
            return
        try:
            self.paths.work.mkdir(parents=True, exist_ok=True)
            tmp = self.paths.work / "progress.json.tmp"
            tmp.write_text(json.dumps(ev.to_dict(), indent=2))
            os.replace(tmp, self.paths.work / "progress.json")
        except Exception:
            pass


class NullReporter(ProgressReporter):
    """Reporter that swallows everything (for tests/library use)."""

    def __init__(self) -> None:
        super().__init__(project="-", paths=None)

    def _persist(self, ev: ProgressEvent) -> None:
        pass
