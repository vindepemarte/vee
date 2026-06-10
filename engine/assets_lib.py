"""Bundled CC0 SFX library resolution."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from .config import ENGINE_ROOT
from .models import SFXCue

log = logging.getLogger("vee.sfx")

SFX_DIR = ENGINE_ROOT / "assets" / "sfx"
MANIFEST = SFX_DIR / "manifest.json"


def sfx_catalog() -> dict[str, Path]:
    """name -> file path for every available SFX."""
    if not MANIFEST.exists():
        return {}
    raw = json.loads(MANIFEST.read_text())
    out: dict[str, Path] = {}
    for name, rel in raw.items():
        p = SFX_DIR / rel
        if p.exists():
            out[name] = p
    return out


def resolve_sfx(cues: list[SFXCue]) -> list[tuple[SFXCue, Path]]:
    catalog = sfx_catalog()
    pairs: list[tuple[SFXCue, Path]] = []
    for cue in cues:
        path = catalog.get(cue.name)
        if path is None:
            log.warning("sfx %r not in catalog — skipping cue at %.1fs",
                        cue.name, cue.t)
            continue
        pairs.append((cue, path))
    return pairs
