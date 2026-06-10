"""PipelineContext: everything a stage needs, plus lazy artifact accessors."""
from __future__ import annotations

import logging
from pathlib import Path

from .config import Config
from .models import EDL, Direction, ProjectInputs, SceneList, Transcript
from .progress import NullReporter, ProgressReporter
from .state import ProjectPaths, ProjectState, load_state

log = logging.getLogger("vee")


class PipelineContext:
    def __init__(self, root: Path, cfg: Config,
                 reporter: ProgressReporter | None = None):
        self.cfg = cfg
        self.paths = ProjectPaths(root)
        self.paths.ensure()
        self.state: ProjectState = load_state(self.paths)
        self.reporter = reporter or NullReporter()
        self._cache: dict[str, object] = {}

    # ------------------------------------------------------------ artifacts
    def _load(self, key: str, path: Path, model: type) -> object:
        if key not in self._cache:
            if not path.exists():
                raise FileNotFoundError(
                    f"artifact '{key}' missing: {path} — did an earlier stage run?")
            self._cache[key] = model.model_validate_json(path.read_text())
        return self._cache[key]

    def save(self, key: str, path: Path, obj) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(obj.model_dump_json(indent=2))
        self._cache[key] = obj

    @property
    def inputs(self) -> ProjectInputs:
        inp: ProjectInputs = self._load("inputs", self.paths.inputs_json,
                                        ProjectInputs)
        # resolve media paths against the CURRENT root (folder gets retagged);
        # also self-heal stale absolute paths from older runs
        for info in (inp.screen, inp.camera, inp.voice):
            if info is None:
                continue
            if not info.path.is_absolute():
                info.path = self.paths.root / info.path
            elif not info.path.exists():
                healed = self.paths.root / info.path.name
                if healed.exists():
                    info.path = healed
        return inp

    @property
    def transcript(self) -> Transcript:
        return self._load("transcript", self.paths.transcript_json, Transcript)

    @property
    def edl(self) -> EDL:
        return self._load("edl", self.paths.edl_json, EDL)

    @property
    def scenes(self) -> SceneList:
        return self._load("scenes", self.paths.scenes_json, SceneList)

    @property
    def direction(self) -> Direction:
        return self._load("direction", self.paths.direction_json, Direction)

    # ------------------------------------------------------------ helpers
    @property
    def has_camera(self) -> bool:
        return self.inputs.camera is not None

    @property
    def master_audio_path(self) -> Path:
        """The (raw) master audio source file."""
        inp = self.inputs
        return (inp.voice or inp.screen).path

    def progress(self, stage: str, frac: float, message: str = "") -> None:
        self.reporter.update(stage, frac, message)
