"""Global configuration loading and access."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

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


LLMProvider = Literal["local", "openrouter", "hybrid", "codex", "claude"]


class OpenRouterCfg(BaseModel):
    base_url: str = "https://openrouter.ai/api/v1"
    api_key: str = ""
    timeout_s: int = 600
    max_retries: int = 3
    app_name: str = "vee video editing engine"
    site_url: str = ""


class CliLLMCfg(BaseModel):
    codex_bin: str = "codex"
    claude_bin: str = "claude"
    timeout_s: int = 900


class LLMCfg(BaseModel):
    # local = Ollama only; openrouter = OpenRouter only; hybrid = expensive
    # editorial reasoning remotely, vision/QC locally; codex/claude = CLI.
    provider: LLMProvider = "local"
    fallback_provider: LLMProvider = "local"

    # Per-task provider overrides. Leave null to follow provider/hybrid rules.
    provider_reasoning: LLMProvider | None = None
    provider_direction: LLMProvider | None = None
    provider_retakes: LLMProvider | None = None
    provider_vision: LLMProvider | None = None
    provider_qc: LLMProvider | None = None
    provider_animation: LLMProvider | None = None

    # Per-task model overrides. For local these are Ollama model names; for
    # OpenRouter they are model slugs; for Codex/Claude they are CLI model args.
    model_reasoning: str = ""
    model_direction: str = ""
    model_retakes: str = ""
    model_vision: str = ""
    model_qc: str = ""
    model_animation: str = ""
    default_openrouter_model: str = "openrouter/auto"
    default_codex_model: str = ""
    default_claude_model: str = ""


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
    think: bool = True            # ask capable models to reason more deeply


class WebCfg(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765


class Config(BaseModel):
    config_path: Path | None = Field(default=None, exclude=True)
    projects_dir: Path = Path("./projects")
    llm: LLMCfg = Field(default_factory=LLMCfg)
    ollama: OllamaCfg = Field(default_factory=OllamaCfg)
    openrouter: OpenRouterCfg = Field(default_factory=OpenRouterCfg)
    cli_llm: CliLLMCfg = Field(default_factory=CliLLMCfg)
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
        path = (path or Path(os.environ.get("VEE_CONFIG", DEFAULT_CONFIG_PATH))).expanduser()
        _load_env_file(path.parent / ".env")
        data: dict[str, Any] = {}
        if path.exists():
            data = yaml.safe_load(path.read_text()) or {}
        _apply_env_overrides(data)
        cfg = cls.model_validate(data)
        cfg = cfg.model_copy(update={
            "config_path": path,
            "projects_dir": _resolve(cfg.projects_dir, relative_to=path.parent)
        })
        return cfg


def _resolve(p: Path, relative_to: Path) -> Path:
    p = Path(os.path.expanduser(str(p)))
    if not p.is_absolute():
        p = (relative_to / p).resolve()
    return p


def active_config_path() -> Path:
    return Path(os.environ.get("VEE_CONFIG", DEFAULT_CONFIG_PATH)).expanduser()


def _load_env_file(path: Path) -> None:
    """Load repo-local .env as defaults; real process env wins."""
    if not path.exists():
        return
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _set_nested(data: dict[str, Any], path: tuple[str, ...], value: str) -> None:
    cur = data
    for key in path[:-1]:
        cur = cur.setdefault(key, {})
    cur[path[-1]] = value


def _apply_env_overrides(data: dict[str, Any]) -> None:
    env_map: dict[str, tuple[str, ...]] = {
        "VEE_LLM_PROVIDER": ("llm", "provider"),
        "VEE_LLM_FALLBACK_PROVIDER": ("llm", "fallback_provider"),
        "VEE_LLM_PROVIDER_REASONING": ("llm", "provider_reasoning"),
        "VEE_LLM_PROVIDER_DIRECTION": ("llm", "provider_direction"),
        "VEE_LLM_PROVIDER_RETAKES": ("llm", "provider_retakes"),
        "VEE_LLM_PROVIDER_VISION": ("llm", "provider_vision"),
        "VEE_LLM_PROVIDER_QC": ("llm", "provider_qc"),
        "VEE_LLM_PROVIDER_ANIMATION": ("llm", "provider_animation"),
        "VEE_LLM_MODEL_REASONING": ("llm", "model_reasoning"),
        "VEE_LLM_MODEL_DIRECTION": ("llm", "model_direction"),
        "VEE_LLM_MODEL_RETAKES": ("llm", "model_retakes"),
        "VEE_LLM_MODEL_VISION": ("llm", "model_vision"),
        "VEE_LLM_MODEL_QC": ("llm", "model_qc"),
        "VEE_LLM_MODEL_ANIMATION": ("llm", "model_animation"),
        "VEE_OPENROUTER_API_KEY": ("openrouter", "api_key"),
        "VEE_OPENROUTER_BASE_URL": ("openrouter", "base_url"),
        "VEE_OPENROUTER_APP_NAME": ("openrouter", "app_name"),
        "VEE_OPENROUTER_SITE_URL": ("openrouter", "site_url"),
        "VEE_OLLAMA_BASE_URL": ("ollama", "base_url"),
        "VEE_OLLAMA_MODEL": ("ollama", "model"),
        "VEE_CODEX_BIN": ("cli_llm", "codex_bin"),
        "VEE_CLAUDE_BIN": ("cli_llm", "claude_bin"),
        "VEE_CODEX_MODEL": ("llm", "default_codex_model"),
        "VEE_CLAUDE_MODEL": ("llm", "default_claude_model"),
    }
    for env, path in env_map.items():
        value = os.environ.get(env)
        if value not in (None, ""):
            _set_nested(data, path, value)


@lru_cache(maxsize=1)
def get_config() -> Config:
    return Config.load()
