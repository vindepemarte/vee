"""Brand kit loading: one-time visual identity used by all generated assets."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

from .config import ENGINE_ROOT

BRANDKIT_DIR = Path(os.environ.get("VEE_BRANDKIT_DIR", ENGINE_ROOT / "brandkit")).expanduser()

DEFAULTS: dict = {
    "name": "My Channel",
    "colors": {
        "background": "#101014",
        "surface": "#1b1b22",
        "primary": "#7c5cff",
        "accent": "#00d4aa",
        "text": "#f5f5f7",
        "muted": "#9a9aa5",
    },
    "fonts": {
        "heading": "Helvetica Neue",
        "body": "Helvetica Neue",
        "mono": "Menlo",
    },
    "logo": None,                 # path to a PNG/SVG, optional
    "captions": {
        "font": "Helvetica Neue",
    },
}


@lru_cache(maxsize=1)
def load_brand() -> dict:
    f = BRANDKIT_DIR / "brand.yaml"
    data = dict(DEFAULTS)
    if f.exists():
        user = yaml.safe_load(f.read_text()) or {}
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(data.get(k), dict):
                data[k] = {**data[k], **v}
            else:
                data[k] = v
    return data


def template_dir() -> Path:
    return BRANDKIT_DIR / "templates"
