"""S05 — Scene detection on the screen recording + vision-model labeling.

Scene boundaries come from PySceneDetect (content detector). One keyframe per
scene is labeled by the configured vision provider so direction knows what is
on screen.
Scene times are stored in the MASTER timebase.
"""
from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path

from pydantic import BaseModel

from ..context import PipelineContext
from ..llm.client import LLMError, client_for
from ..media import FFMPEG
from ..models import Scene, SceneLabel, SceneList

log = logging.getLogger("vee.scenes")

STAGE = "scenes"

MAX_LLM_SCENES = 48
MIN_SCENE_S = 2.0


class SceneVerdict(BaseModel):
    label: SceneLabel
    description: str = ""


SYSTEM_PROMPT = """\
You label one frame of a screen recording for a video editing system.
Pick the single best label:
- code-editor: an IDE / text editor with source code
- terminal: a console or terminal window dominates
- browser: a web browser page
- slides: a presentation slide or keynote
- design-tool: figma/photoshop/canva style canvas
- static: mostly unchanging desktop/wallpaper/document
- talking-only: no meaningful screen content (placeholder, blank, camera feed)
- other: anything else
Description: ONE short sentence of what is concretely visible (app names,
page titles, what the code/page is about). No speculation."""


def run(ctx: PipelineContext) -> None:
    screen = ctx.inputs.screen
    offset = ctx.inputs.sync.screen_s  # screen_t = master_t + offset

    ctx.progress(STAGE, 0.05, "detecting scene boundaries")
    boundaries = _detect_scenes(screen.path)
    scenes = _to_scenes(boundaries, screen.duration_s, offset,
                        ctx.edl.source_duration_s)
    log.info("scenes: %d scenes detected", len(scenes))

    ctx.progress(STAGE, 0.35, f"labeling {len(scenes)} scenes with AI")
    try:
        _label_scenes(ctx, scenes, screen.path, offset)
    except LLMError as e:
        log.warning("scene labeling failed (%s) — proceeding with 'other'", e)

    ctx.save("scenes", ctx.paths.scenes_json, SceneList(scenes=scenes))


def _detect_scenes(path: Path) -> list[float]:
    from scenedetect import ContentDetector, detect
    try:
        detected = detect(str(path), ContentDetector(threshold=27.0),
                          show_progress=False)
    except Exception as e:
        log.warning("pyscenedetect failed (%s) — single scene fallback", e)
        return []
    return [s[0].get_seconds() for s in detected if s[0].get_seconds() > 0]


def _to_scenes(starts_screen_t: list[float], screen_dur: float,
               offset: float, master_dur: float) -> list[Scene]:
    """Convert screen-time boundaries into master-time scenes, merge tiny ones."""
    cuts_master = sorted(t - offset for t in starts_screen_t)
    cuts_master = [t for t in cuts_master if 0 < t < master_dur]

    merged: list[float] = []
    for t in cuts_master:
        if not merged or t - merged[-1] >= MIN_SCENE_S:
            merged.append(t)

    edges = [0.0, *merged, master_dur]
    return [Scene(id=i, start=a, end=b)
            for i, (a, b) in enumerate(zip(edges, edges[1:])) if b - a > 0.01]


def _label_scenes(ctx: PipelineContext, scenes: list[Scene],
                  screen_path: Path, offset: float) -> None:
    todo = scenes
    if len(scenes) > MAX_LLM_SCENES:
        todo = sorted(scenes, key=lambda s: s.end - s.start,
                      reverse=True)[:MAX_LLM_SCENES]

    client = client_for(ctx.cfg, "vision")
    with tempfile.TemporaryDirectory(prefix="vee_scenes_") as td:
        for n, scene in enumerate(todo):
            mid_screen_t = (scene.start + scene.end) / 2 + offset
            frame = Path(td) / f"scene_{scene.id}.jpg"
            try:
                subprocess.run(
                    [FFMPEG, "-v", "error", "-ss", f"{max(mid_screen_t, 0):.2f}",
                     "-i", str(screen_path), "-frames:v", "1",
                     "-vf", "scale=1280:-2", "-q:v", "5", str(frame)],
                    check=True, capture_output=True, timeout=120)
                verdict = client.structured(
                    SceneVerdict, system=SYSTEM_PROMPT,
                    user="Label this frame.", images=[frame],
                    temperature=0.0, num_ctx=4096)
                scene.label = verdict.label
                scene.description = verdict.description[:200]
            except Exception as e:
                log.debug("scene %d labeling failed: %s", scene.id, e)
            ctx.progress(STAGE, 0.35 + 0.6 * (n + 1) / len(todo),
                         f"labeled scene {n + 1}/{len(todo)}")

    # propagate labels to unlabeled (tiny) scenes from their predecessor
    for prev, cur in zip(scenes, scenes[1:]):
        if cur.label == "other" and not cur.description:
            cur.label, cur.description = prev.label, prev.description
    client.unload()
