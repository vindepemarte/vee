"""Timeline compiler: EDL + Direction + sync offsets → concrete render plan.

The edited timeline is the concatenation of EDL keep-segments. Keeps are
split wherever a layout span boundary falls inside them, so every rendered
segment has exactly one layout. Fullscreen insertions (title cards, slides)
become standalone segments spliced into the concat list; overlay insertions
and SFX are applied in the final pass.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..models import EDL, Direction, Insertion, LayoutSpan, ProjectInputs


@dataclass
class FootageSegment:
    idx: int
    master_start: float
    master_end: float
    edited_start: float
    layout: str                      # camera-full | camera-pip | screen-only | screen-zoom
    zoom: tuple[float, float, float, float] | None = None

    @property
    def duration(self) -> float:
        return self.master_end - self.master_start


@dataclass
class CardSegment:
    """A fullscreen generated asset spliced into the timeline."""
    idx: int
    asset: Path
    edited_start: float
    duration: float


@dataclass
class RenderPlan:
    width: int
    height: int
    fps: float
    segments: list[FootageSegment | CardSegment] = field(default_factory=list)
    overlays: list[tuple[Insertion, Path]] = field(default_factory=list)
    # fullscreen cards as (pre-shift edited t, duration) — every timestamp on
    # the edited timeline must be shifted by the cards spliced before it
    card_events: list[tuple[float, float]] = field(default_factory=list)
    edited_duration: float = 0.0
    screen_offset: float = 0.0
    camera_offset: float | None = None

    def to_final(self, edited_t: float) -> float:
        """Map a pre-card edited-timeline instant to the final timeline."""
        return edited_t + sum(d for (ct, d) in self.card_events
                              if ct <= edited_t + 1e-6)


def master_to_edited(t: float, edl: EDL) -> float | None:
    """Map a master-timebase instant to the edited timeline (None if cut)."""
    acc = 0.0
    for k in edl.keeps:
        if k.start <= t <= k.end:
            return acc + (t - k.start)
        acc += k.duration
    return None


def edited_to_master(t: float, edl: EDL) -> float:
    acc = 0.0
    for k in edl.keeps:
        if t <= acc + k.duration:
            return k.start + (t - acc)
        acc += k.duration
    return edl.keeps[-1].end if edl.keeps else 0.0


def build_plan(inputs: ProjectInputs, edl: EDL, direction: Direction | None,
               width: int, height: int, fps_cfg: float | None,
               card_assets: dict[int, Path] | None = None,
               overlay_assets: dict[int, Path] | None = None) -> RenderPlan:
    fps = fps_cfg or inputs.screen.fps or 30.0
    plan = RenderPlan(
        width=width, height=height, fps=round(fps, 3),
        screen_offset=inputs.sync.screen_s,
        camera_offset=inputs.sync.camera_s,
    )

    default_layout = "camera-pip" if inputs.camera else "screen-only"
    layouts = direction.layouts if direction and direction.layouts else [
        LayoutSpan(start=0.0, end=edl.source_duration_s, layout=default_layout)
    ]
    if inputs.camera is None:
        # No camera: degrade any camera layout to screen-only.
        layouts = [
            ls.model_copy(update={"layout": "screen-only"})
            if ls.layout in ("camera-full", "camera-pip") else ls
            for ls in layouts
        ]

    # 1. footage segments: keeps split at layout boundaries
    edited_t = 0.0
    pieces: list[FootageSegment] = []
    for keep in edl.keeps:
        for a, b, ls in _slice_by_layouts(keep.start, keep.end, layouts):
            pieces.append(FootageSegment(
                idx=0, master_start=a, master_end=b, edited_start=edited_t,
                layout=ls.layout, zoom=ls.zoom))
            edited_t += b - a

    # 2. splice fullscreen card insertions (shift later footage)
    cards: list[CardSegment] = []
    if direction and card_assets:
        fullscreen = [(i, ins) for i, ins in enumerate(direction.insertions)
                      if ins.mode == "fullscreen" and i in card_assets]
        fullscreen.sort(key=lambda p: p[1].t)
        shift = 0.0
        for i, ins in fullscreen:
            t = round((ins.t + shift) * plan.fps) / plan.fps  # frame grid
            pieces, t = _split_at(pieces, t)
            cards.append(CardSegment(idx=0, asset=card_assets[i],
                                     edited_start=t, duration=ins.duration_s))
            for p in pieces:
                if p.edited_start >= t:
                    p.edited_start += ins.duration_s
            plan.card_events.append((t - shift, ins.duration_s))
            shift += ins.duration_s

    merged: list[FootageSegment | CardSegment] = sorted(
        [*pieces, *cards], key=lambda s: s.edited_start)
    for n, seg in enumerate(merged):
        seg.idx = n
    plan.segments = merged
    plan.edited_duration = sum(s.duration for s in merged)

    # 3. overlay insertions (rendered in final pass) — shifted past cards
    if direction and overlay_assets:
        for i, ins in enumerate(direction.insertions):
            if ins.mode == "overlay" and i in overlay_assets:
                shifted = ins.model_copy(update={"t": plan.to_final(ins.t)})
                plan.overlays.append((shifted, overlay_assets[i]))
    return plan


def _slice_by_layouts(start: float, end: float,
                      layouts: list[LayoutSpan]):
    """Yield (a, b, layout_span) sub-slices of [start, end)."""
    out = []
    for ls in sorted(layouts, key=lambda l: l.start):
        a, b = max(start, ls.start), min(end, ls.end)
        if b - a > 1e-3:
            out.append((a, b, ls))
    if not out:  # no layout covers this span — fall back to first layout
        out = [(start, end, layouts[0])]
    # fill gaps with the previous layout to guarantee full coverage
    filled = []
    cursor = start
    for a, b, ls in out:
        if a - cursor > 1e-3:
            filled.append((cursor, a, ls))
        filled.append((a, b, ls))
        cursor = b
    if end - cursor > 1e-3:
        filled.append((cursor, end, out[-1][2]))
    return filled


def _split_at(pieces: list[FootageSegment], t: float):
    """Split footage so an insertion lands on a boundary; snap to nearest one
    if it falls within 0.75s (avoids 0.1s slivers)."""
    boundaries = [p.edited_start for p in pieces] + (
        [pieces[-1].edited_start + pieces[-1].duration] if pieces else [])
    if boundaries:
        nearest = min(boundaries, key=lambda b: abs(b - t))
        if abs(nearest - t) <= 0.75:
            return pieces, nearest
    for p in list(pieces):
        if p.edited_start < t < p.edited_start + p.duration:
            cut = t - p.edited_start
            right = FootageSegment(
                idx=0, master_start=p.master_start + cut, master_end=p.master_end,
                edited_start=t, layout=p.layout, zoom=p.zoom)
            p.master_end = p.master_start + cut
            pieces.insert(pieces.index(p) + 1, right)
            return pieces, t
    return pieces, t
