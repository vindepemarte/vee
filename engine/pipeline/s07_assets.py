"""S07 — Render every insertion from the direction into a video asset."""
from __future__ import annotations

import json
import logging

from ..context import PipelineContext
from ..render.hyperframes import render_template

log = logging.getLogger("vee.assets")

STAGE = "assets"


def run(ctx: PipelineContext) -> None:
    direction = ctx.direction
    insertions = direction.insertions
    if not insertions:
        (ctx.paths.assets / "index.json").write_text(
            json.dumps({"cards": {}, "overlays": {}}))
        return

    cards: dict[int, str] = {}
    overlays: dict[int, str] = {}
    for n, ins in enumerate(insertions):
        alpha = ins.mode == "overlay"
        out = ctx.paths.assets / f"ins_{n:02d}_{ins.kind}"
        ctx.progress(STAGE, n / len(insertions),
                     f"rendering {ins.kind} ({n + 1}/{len(insertions)})")
        try:
            rendered = render_template(ins.template, ins.content,
                                       ins.duration_s, out, alpha=alpha)
        except Exception as e:
            log.warning("asset %s failed (%s) — dropping insertion", ins.kind, e)
            continue
        (overlays if alpha else cards)[n] = str(rendered)

    (ctx.paths.assets / "index.json").write_text(json.dumps(
        {"cards": cards, "overlays": overlays}, indent=2))
    log.info("assets: %d cards, %d overlays", len(cards), len(overlays))
