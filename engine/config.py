"""Global configuration loading and access."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

ENGINE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ENGINE_ROOT / "config.yaml"
USER_STATE_DIR = Path(os.environ.get("VEE_STATE_DIR", Path.home() / ".vee"))


class OllamaCfg(BaseModel):
    base_url: str = "http://127.0.0.1:11434"
    model: str = "gemma4:12b"
    keep_alive: int | str = 0
    timeout_s: int = 600
    max_retries: int = 3


class AsrCfg(BaseModel):
    model: str = "large-v3"
    device: str = "cpu"
    compute_type: str = "int8"
    batch_size: int = 8
    language: str = "en"


class AudioCfg(BaseModel):
    denoise: bool = True
    target_lufs: float = -14.0
    true_peak: float = -1.5
    lra: float = 11.0
    presence_eq_db: float = 2.5
    highpass_hz: int = 80


class CutsCfg(BaseModel):
    silence_gap_s: float = 0.6
    pad_s: float = 0.15
    min_segment_s: float = 0.4
    llm_adjudication: bool = True


class PipCfg(BaseModel):
    size: float = 0.26
    corner: str = "bottom-right"
    margin: float = 0.03
    radius_frac: float = 0.16


class RenderCfg(BaseModel):
    width: int = 1920
    height: int = 1080
    encoder: str = "h264_videotoolbox"
    bitrate: str = "10M"
    fps: float | None = None
    pip: PipCfg = Field(default_factory=PipCfg)


class CaptionsCfg(BaseModel):
    enabled: bool = True
    max_words_per_line: int = 6
    max_line_duration_s: float = 4.0


class ShortsCfg(BaseModel):
    enabled: bool = True
    max_clips: int = 3
    min_s: float = 30
    max_s: float = 90


class QcCfg(BaseModel):
    enabled: bool = True
    max_fix_iterations: int = 2
    llm_spot_check: bool = True


class DirectionCfg(BaseModel):
    enabled: bool = True
    think: bool = True            # allow Gemma thinking for editorial judgment


class WebCfg(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765


class Config(BaseModel):
    projects_dir: Path = Path("./projects")
    ollama: OllamaCfg = Field(default_factory=OllamaCfg)
    asr: AsrCfg = Field(default_factory=AsrCfg)
    audio: AudioCfg = Field(default_factory=AudioCfg)
    cuts: CutsCfg = Field(default_factory=CutsCfg)
    render: RenderCfg = Field(default_factory=RenderCfg)
    captions: CaptionsCfg = Field(default_factory=CaptionsCfg)
    shorts: ShortsCfg = Field(default_factory=ShortsCfg)
    direction: DirectionCfg = Field(default_factory=DirectionCfg)
    review_gate: bool = False
    qc: QcCfg = Field(default_factory=QcCfg)
    web: WebCfg = Field(default_factory=WebCfg)

    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        path = path or Path(os.environ.get("VEE_CONFIG", DEFAULT_CONFIG_PATH))
        data: dict[str, Any] = {}
        if path.exists():
            data = yaml.safe_load(path.read_text()) or {}
        cfg = cls.model_validate(data)
        cfg = cfg.model_copy(update={
            "projects_dir": _resolve(cfg.projects_dir, relative_to=path.parent)
        })
        return cfg


def _resolve(p: Path, relative_to: Path) -> Path:
    p = Path(os.path.expanduser(str(p)))
    if not p.is_absolute():
        p = (relative_to / p).resolve()
    return p


@lru_cache(maxsize=1)
def get_config() -> Config:
    return Config.load()
