"""S06 — Direction: the configured model plans visuals and metadata.

The model sees ONE timeline — the EDITED video (post-cut). We convert layout
and shorts spans back to master time afterwards. The model never free-forms
visuals: it fills slots in the fixed brand template catalog. Everything it
returns passes through hard sanitization before becoming direction.json.
"""
from __future__ import annotations

import logging
from typing import Literal

from pydantic import AliasChoices, BaseModel, Field

from ..assets_lib import sfx_catalog
from ..context import PipelineContext
from ..llm.client import client_for
from ..models import (Chapter, Direction, Insertion, LayoutSpan, SFXCue,
                      ShortPick, VideoMetadata)
from ..render.timeline import edited_to_master, master_to_edited
from ..state import TAG_REVIEW

log = logging.getLogger("vee.direct")

STAGE = "direct"

TEMPLATE_CATALOG = """\
Available visual templates (you fill the text slots, design is fixed):
- title-card   (fullscreen, 3.5s) : opening card. slots: title, subtitle
- chapter-card (fullscreen, 2.5s) : section break. slots: title
- slide        (fullscreen, 5s)   : animated bullet slide summarizing steps,
                                    a list, or key takeaways just explained.
                                    slots: title + 2-5 short bullets
- callout      (overlay, 2-8s)    : text pill over footage for a key fact,
                                    term, command or number. slot: text
- end-card     (fullscreen, 5s)   : closing card. slots: title, subtitle"""

LAYOUT_RULES = """\
Layout rules (camera available: {has_camera}):
- camera-full : ONLY for intro greeting, outro, or moments where the speaker
  talks without meaningful screen content (scene label talking-only/static).
- camera-pip  : default during demos/explanations when camera exists.
- screen-only : when the screen needs full attention (dense code, small text)
  or when there is no camera.
Spans must cover the whole video in order, no overlaps, change layout at
natural content boundaries (scene changes, topic shifts), not mid-sentence.
Keep each span >= 8s; do not flip layouts more than ~once per 20-40s."""


# Models sometimes drift to `start`/`end`/`t` despite the schema; accept the
# common variants instead of burning a retry on them.
_START = AliasChoices("start_s", "start")
_END = AliasChoices("end_s", "end")
_T = AliasChoices("t_s", "t", "time_s")


class LLMLayout(BaseModel):
    start_s: float = Field(validation_alias=_START)
    end_s: float = Field(validation_alias=_END)
    layout: Literal["camera-full", "camera-pip", "screen-only"]


class LLMCard(BaseModel):
    t_s: float = Field(default=0.0, validation_alias=_T)
    title: str
    subtitle: str = ""


class LLMCallout(BaseModel):
    t_s: float = Field(validation_alias=_T)
    duration_s: float = Field(default=4.0,
                              validation_alias=AliasChoices("duration_s",
                                                            "duration"))
    text: str


class LLMSfx(BaseModel):
    t_s: float = Field(validation_alias=_T)
    name: str


class LLMChapter(BaseModel):
    t_s: float = Field(validation_alias=_T)
    title: str


class LLMShort(BaseModel):
    start_s: float = Field(validation_alias=_START)
    end_s: float = Field(validation_alias=_END)
    hook: str = ""


class LLMSlide(BaseModel):
    t_s: float = Field(validation_alias=_T)
    title: str
    bullets: list[str] = Field(default_factory=list)


class LLMDirection(BaseModel):
    layouts: list[LLMLayout]
    title_card: LLMCard | None = None
    chapter_cards: list[LLMChapter] = Field(default_factory=list)
    slides: list[LLMSlide] = Field(default_factory=list)
    callouts: list[LLMCallout] = Field(default_factory=list)
    end_card: LLMCard | None = None
    sfx: list[LLMSfx] = Field(default_factory=list)
    chapters: list[LLMChapter] = Field(default_factory=list)
    shorts: list[LLMShort] = Field(default_factory=list)
    title: str = ""
    description: str = ""
    tags: list[str] = Field(default_factory=list)


SYSTEM_PROMPT = """\
You are the creative director of a YouTube tech/screencast channel, turning a
raw edited screencast into a polished, watchable, VISUALLY RICH video. You
receive the edited transcript (with timestamps of the FINAL video), what is
visible on screen, and a fixed template catalog. Decide:
1. layouts: when the camera is fullscreen, a small square bubble, or hidden
2. a title card at the start, a chapter card at EVERY section change
   (roughly every 2-5 minutes of content), an end card
3. supporting visuals throughout — this matters: aim for roughly ONE
   supporting visual every 30-60 seconds wherever the narration provides
   concrete material:
   - a callout when a key fact, command, term or number is stated
   - a slide (title + 2-5 short bullets) right AFTER a multi-step
     explanation, a list, or at the end of a section as a recap
   Never invent content — every visual quotes or summarizes what was
   actually said. Skip stretches with nothing concrete.
4. whoosh SFX at every chapter transition (they are mixed subtly)
5. YouTube chapters matching the chapter cards, video title (catchy but
   honest), description (2-4 sentences + what viewers learn), 5-10 tags
6. shorts: ALWAYS pick highlight spans if the video is longer than a minute —
   the strongest hooks with a payoff (a result shown, a tip completed)
All timestamps refer to the edited video timeline you are shown."""


import contextlib
import math
import threading
import time


@contextlib.contextmanager
def _llm_ticker(ctx: PipelineContext, lo: float, hi: float, msg: str,
                tau_s: float = 90.0):
    """Creep stage progress toward `hi` while a long LLM call runs, so the
    dashboard bar and ETA keep moving instead of freezing."""
    stop = threading.Event()
    start = time.time()

    def tick() -> None:
        while not stop.wait(4.0):
            frac = lo + (hi - lo) * (1 - math.exp(-(time.time() - start) / tau_s))
            ctx.progress(STAGE, frac, msg)

    t = threading.Thread(target=tick, daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        t.join(timeout=1)


def run(ctx: PipelineContext) -> None:
    t, edl = ctx.transcript, ctx.edl
    edited_dur = edl.edited_duration_s
    has_camera = ctx.has_camera

    ctx.progress(STAGE, 0.1, "assembling editorial brief")
    brief = _build_brief(ctx, edited_dur, has_camera)

    ctx.progress(STAGE, 0.2, "AI directing the edit")
    client = client_for(ctx.cfg, "direction")
    with _llm_ticker(ctx, 0.2, 0.75, "AI directing the edit"):
        raw = client.structured(
            LLMDirection, system=SYSTEM_PROMPT, user=brief,
            think=ctx.cfg.direction.think, temperature=0.4, num_ctx=32768)
    client.unload()

    ctx.progress(STAGE, 0.8, "validating direction")
    direction = _sanitize(ctx, raw, edited_dur, has_camera)
    ctx.save("direction", ctx.paths.direction_json, direction)
    _write_edit_plan(ctx, direction)
    log.info("direct: %d layouts, %d insertions, %d chapters, %d shorts",
             len(direction.layouts), len(direction.insertions),
             len(direction.chapters), len(direction.shorts))


# ------------------------------------------------------------------ brief

def _build_brief(ctx: PipelineContext, edited_dur: float,
                 has_camera: bool) -> str:
    t, edl = ctx.transcript, ctx.edl

    lines = []
    for seg in t.segments:
        et = master_to_edited((seg.s + seg.e) / 2, edl)
        if et is not None:
            lines.append(f"[{et:06.1f}] {seg.text}")

    scene_lines = []
    for sc in ctx.scenes.scenes:
        a = master_to_edited(sc.start + 0.05, edl)
        b = master_to_edited(sc.end - 0.05, edl)
        if a is None and b is None:
            continue
        a = a if a is not None else 0.0
        b = b if b is not None else edited_dur
        scene_lines.append(f"[{a:06.1f}-{b:06.1f}] {sc.label}: {sc.description}")

    sfx_names = ", ".join(sorted(sfx_catalog())) or "none available"
    notes = f"\nCreator notes:\n{ctx.inputs.notes}\n" if ctx.inputs.notes else ""

    return f"""Edited video duration: {edited_dur:.1f}s
Camera track available: {has_camera}

{TEMPLATE_CATALOG}

Available SFX names: {sfx_names}

{LAYOUT_RULES.format(has_camera=has_camera)}
{notes}
On-screen content (label: description):
{chr(10).join(scene_lines)}

Edited transcript:
{chr(10).join(lines)}

Also pick 1-{ctx.cfg.shorts.max_clips} self-contained highlight spans of
{ctx.cfg.shorts.min_s:.0f}-{ctx.cfg.shorts.max_s:.0f} seconds that work as
standalone vertical shorts (a hook, a payoff), with a short hook text."""


# ------------------------------------------------------------------ sanitize

def _sanitize(ctx: PipelineContext, raw: LLMDirection, edited_dur: float,
              has_camera: bool) -> Direction:
    edl = ctx.edl
    clamp = lambda v, lo, hi: max(lo, min(hi, v))

    # --- layouts: clamp, order, fill gaps, merge, convert to master time
    default = "camera-pip" if has_camera else "screen-only"
    spans: list[tuple[float, float, str]] = []
    for l in sorted(raw.layouts, key=lambda x: x.start_s):
        a, b = clamp(l.start_s, 0, edited_dur), clamp(l.end_s, 0, edited_dur)
        layout = l.layout
        if not has_camera and layout in ("camera-full", "camera-pip"):
            layout = "screen-only"
        if b - a >= 1.0:
            spans.append((a, b, layout))
    filled: list[tuple[float, float, str]] = []
    cursor = 0.0
    for a, b, lay in spans:
        if a > cursor + 0.01:
            if a - cursor < 3.0 and filled:
                filled[-1] = (filled[-1][0], a, filled[-1][2])  # extend prev
            else:
                filled.append((cursor, a, default))
        filled.append((max(a, cursor), b, lay))
        cursor = max(cursor, b)
    if cursor < edited_dur - 0.01:
        if edited_dur - cursor < 3.0 and filled:
            filled[-1] = (filled[-1][0], edited_dur, filled[-1][2])
        else:
            filled.append((cursor, edited_dur, default))
    merged: list[list] = []
    for a, b, lay in filled:
        if merged and merged[-1][2] == lay and a - merged[-1][1] < 0.02:
            merged[-1][1] = b
        else:
            merged.append([a, b, lay])
    layouts = [LayoutSpan(start=edited_to_master(a, edl),
                          end=edited_to_master(b, edl), layout=lay)
               for a, b, lay in merged]
    if layouts:
        layouts[0].start = 0.0
        layouts[-1].end = edl.source_duration_s

    # --- insertions
    insertions: list[Insertion] = []
    if raw.title_card and raw.title_card.title.strip():
        insertions.append(Insertion(
            kind="title-card", template="title-card", t=0.0, duration_s=3.5,
            mode="fullscreen",
            content={"title": raw.title_card.title.strip()[:70],
                     "subtitle": raw.title_card.subtitle.strip()[:90]}))
    for ch in raw.chapter_cards[:10]:
        if ch.title.strip():
            insertions.append(Insertion(
                kind="chapter-card", template="chapter-card",
                t=clamp(ch.t_s, 0, edited_dur), duration_s=2.5,
                mode="fullscreen", content={"title": ch.title.strip()[:60]}))
    for sl in raw.slides[:8]:
        bullets = [b.strip()[:80] for b in sl.bullets if b.strip()][:5]
        if sl.title.strip() and bullets:
            insertions.append(Insertion(
                kind="slide", template="slide",
                t=clamp(sl.t_s, 0, edited_dur), duration_s=5.0,
                mode="fullscreen",
                content={"title": sl.title.strip()[:60],
                         "bullets": "\n".join(bullets)}))
    for co in raw.callouts[:14]:
        if co.text.strip():
            d = clamp(co.duration_s, 2.0, 8.0)
            insertions.append(Insertion(
                kind="callout", template="callout",
                t=clamp(co.t_s, 0, max(edited_dur - d, 0)), duration_s=d,
                mode="overlay", content={"text": co.text.strip()[:120]}))
    if raw.end_card and raw.end_card.title.strip():
        insertions.append(Insertion(
            kind="end-card", template="end-card",
            t=edited_dur, duration_s=5.0, mode="fullscreen",
            content={"title": raw.end_card.title.strip()[:70],
                     "subtitle": raw.end_card.subtitle.strip()[:90]}))

    # --- sfx: known names only, and GUARANTEED whoosh on every fullscreen
    # card (transitions must always be heard — not model-optional)
    known = set(sfx_catalog())
    sfx = [SFXCue(t=clamp(s.t_s, 0, edited_dur), name=s.name, gain_db=-10.0)
           for s in raw.sfx if s.name in known][:12]
    if "whoosh" in known:
        for ins in insertions:
            if ins.mode != "fullscreen":
                continue
            if not any(abs(c.t - ins.t) < 0.5 for c in sfx):
                sfx.append(SFXCue(t=ins.t, name="whoosh", gain_db=-10.0))
    sfx.sort(key=lambda c: c.t)

    # --- chapters
    chapters = []
    for ch in sorted(raw.chapters, key=lambda c: c.t_s)[:12]:
        if ch.title.strip() and (not chapters or
                                 ch.t_s - chapters[-1].t >= 10):
            chapters.append(Chapter(t=clamp(ch.t_s, 0, edited_dur),
                                    title=ch.title.strip()[:60]))

    # --- shorts: convert to master spans
    shorts = []
    for s in raw.shorts[: ctx.cfg.shorts.max_clips]:
        a = clamp(s.start_s, 0, edited_dur)
        b = clamp(s.end_s, 0, edited_dur)
        if b - a < ctx.cfg.shorts.min_s:
            continue
        b = min(b, a + ctx.cfg.shorts.max_s)
        shorts.append(ShortPick(start=edited_to_master(a, edl),
                                end=edited_to_master(b, edl),
                                hook=(s.hook.strip() or raw.title.strip()
                                      or "Watch this")[:80]))
    if not shorts and ctx.cfg.shorts.enabled and edited_dur >= ctx.cfg.shorts.min_s:
        longest = max(edl.keeps, key=lambda k: k.duration, default=None)
        if longest and longest.duration >= ctx.cfg.shorts.min_s:
            b = min(longest.end, longest.start + ctx.cfg.shorts.max_s)
            shorts.append(ShortPick(
                start=longest.start, end=b,
                hook=(raw.title or "Watch this")[:80]))
        else:
            b = min(min(ctx.cfg.shorts.max_s, 60.0), edited_dur)
            shorts.append(ShortPick(
                start=edited_to_master(0.0, edl),
                end=edited_to_master(b, edl),
                hook=(raw.title or "Watch this")[:80]))

    return Direction(
        layouts=layouts, insertions=insertions, sfx=sfx, chapters=chapters,
        shorts=shorts,
        metadata=VideoMetadata(title=raw.title.strip()[:100],
                               description=raw.description.strip()[:4500],
                               tags=[t.strip()[:40] for t in raw.tags[:12]
                                     if t.strip()]))


# ------------------------------------------------------------------ edit plan

def _write_edit_plan(ctx: PipelineContext, d: Direction) -> None:
    def ts(x: float) -> str:
        m, s = divmod(int(x), 60)
        return f"{m:02d}:{s:02d}"

    lines = [
        f"# Edit plan — {ctx.state.project_name}", "",
        f"Proposed title: **{d.metadata.title or '(none)'}**", "",
        "## Layouts (source time)", "",
    ]
    for l in d.layouts:
        lines.append(f"- `{ts(l.start)}–{ts(l.end)}` {l.layout}")
    lines += ["", "## Inserted visuals (edited time)", ""]
    for i in d.insertions:
        what = i.content.get("title") or i.content.get("text", "")
        lines.append(f"- `{ts(i.t)}` {i.kind} ({i.mode}, {i.duration_s:.1f}s): {what}")
    lines += ["", "## Chapters", ""]
    for c in d.chapters:
        lines.append(f"- `{ts(c.t)}` {c.title}")
    lines += ["", "## Shorts picks (source time)", ""]
    for s in d.shorts:
        lines.append(f"- `{ts(s.start)}–{ts(s.end)}` hook: {s.hook}")
    if ctx.state.review_requested:
        lines += ["", "---",
                  "To adjust: edit `work/direction.json` (this file is a "
                  "read-only view), then run `vee review <folder>` or approve "
                  "in the dashboard."]
    ctx.paths.output.mkdir(exist_ok=True)
    ctx.paths.edit_plan_md.write_text("\n".join(lines) + "\n")
