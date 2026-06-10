"""Watch-folder daemon: processes *_undone projects and serves the dashboard.

One process, two duties:
  - watcher thread: scans projects_dir, debounces (folder must be size-stable),
    queues projects, runs the pipeline one at a time
  - uvicorn serving the FastAPI dashboard with live SSE progress
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config
from .progress import ProgressEvent, ProgressReporter
from .runner import RunOutcome, compute_skips, run_project
from .state import (TAG_DONE, TAG_FAILED, TAG_PROCESSING, TAG_REVIEW,
                    TAG_UNDONE, TAG_UNDONE_REVIEW, folder_tag,
                    project_base_name, stage_done)

log = logging.getLogger("vee.daemon")

STABLE_CHECKS = 2          # consecutive identical size scans before pickup
SCAN_INTERVAL_S = 5.0


def folder_size(p: Path) -> int:
    total = 0
    for f in p.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


@dataclass
class DaemonState:
    """Shared state between watcher thread and web app."""
    cfg: Config
    queue_names: list[str] = field(default_factory=list)
    current: str | None = None
    last_event: ProgressEvent | None = None
    history: list[dict] = field(default_factory=list)
    subscribers: list[queue.Queue] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def publish(self, payload: dict) -> None:
        with self.lock:
            subs = list(self.subscribers)
        for q in subs:
            try:
                q.put_nowait(payload)
            except queue.Full:
                pass

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=500)
        with self.lock:
            self.subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.lock:
            if q in self.subscribers:
                self.subscribers.remove(q)


class Watcher(threading.Thread):
    def __init__(self, state: DaemonState):
        super().__init__(daemon=True, name="vee-watcher")
        self.state = state
        self._sizes: dict[str, tuple[int, int]] = {}  # name -> (size, stable_count)

    def run(self) -> None:
        cfg = self.state.cfg
        cfg.projects_dir.mkdir(parents=True, exist_ok=True)
        log.info("watching %s", cfg.projects_dir)
        while True:
            try:
                self._scan_once()
            except Exception:
                log.exception("watcher scan failed")
            time.sleep(SCAN_INTERVAL_S)

    def _candidates(self) -> list[Path]:
        out = []
        for p in sorted(self.state.cfg.projects_dir.iterdir()):
            if not p.is_dir():
                continue
            tag = folder_tag(p)
            if tag in (TAG_UNDONE, TAG_UNDONE_REVIEW):
                out.append(p)
            elif tag == TAG_REVIEW and (
                    (p / "work" / "plan_approved").exists()
                    or not stage_done(p, "direct")):
                out.append(p)
            elif tag == TAG_PROCESSING and self.state.current is None:
                # orphaned by a crash — resume it
                out.append(p)
        return out

    def _scan_once(self) -> None:
        for p in self._candidates():
            name = p.name
            if self.state.current == project_base_name(p):
                continue
            size = folder_size(p)
            prev, stable = self._sizes.get(name, (-1, 0))
            stable = stable + 1 if size == prev else 0
            self._sizes[name] = (size, stable)
            if stable >= STABLE_CHECKS:
                del self._sizes[name]
                self._process(p)

    def _process(self, root: Path) -> None:
        st = self.state
        base = project_base_name(root)
        st.current = base
        st.publish({"type": "started", "project": base})
        log.info("processing %s", root.name)

        reporter = ProgressReporter(base, skipped=compute_skips(st.cfg))

        def on_event(ev: ProgressEvent) -> None:
            st.last_event = ev
            st.publish({"type": "progress", **ev.to_dict()})

        reporter.subscribe(on_event)
        started = time.time()
        try:
            result = run_project(root, st.cfg, reporter)
            outcome, err = result.outcome.value, result.error
        except Exception as e:
            log.exception("pipeline crashed for %s", root.name)
            outcome, err = RunOutcome.FAILED.value, str(e)
        st.history.insert(0, {
            "project": base, "outcome": outcome, "error": err,
            "took_s": round(time.time() - started, 1),
            "finished_at": time.time(),
        })
        st.history[:] = st.history[:50]
        st.current = None
        st.last_event = None
        st.publish({"type": "finished", "project": base,
                    "outcome": outcome, "error": err})


def main() -> None:
    import socket

    import uvicorn

    from .web.app import create_app

    cfg = Config.load()
    # refuse to start twice: two daemons would double-process projects
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind((cfg.web.host, cfg.web.port))
        probe.close()
    except OSError:
        print(f"vee daemon already running (dashboard busy on "
              f"http://{cfg.web.host}:{cfg.web.port}) — not starting a second one.")
        return
    state = DaemonState(cfg=cfg)
    Watcher(state).start()

    app = create_app(state)
    log.info("dashboard: http://%s:%d", cfg.web.host, cfg.web.port)
    uvicorn.run(app, host=cfg.web.host, port=cfg.web.port, log_level="warning")
