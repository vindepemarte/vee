"""ASS caption generation from the transcript, remapped to the edited timeline."""
from __future__ import annotations

import re
from pathlib import Path

import pysubs2

from ..models import EDL, Transcript, Word
from .timeline import master_to_edited

PUNCT_BREAK = re.compile(r"[.!?…]$")


def caption_style(width: int, height: int, *, shorts: bool = False,
                  brand: dict | None = None) -> pysubs2.SSAStyle:
    brand = brand or {}
    scale = min(width, height) / 1080
    style = pysubs2.SSAStyle()
    style.fontname = brand.get("font", "Helvetica Neue")
    style.fontsize = int((84 if shorts else 52) * scale)
    style.bold = True
    style.primarycolor = pysubs2.Color(255, 255, 255)
    style.outlinecolor = pysubs2.Color(12, 12, 16)
    style.backcolor = pysubs2.Color(0, 0, 0, 96)
    style.outline = max(2, int(3 * scale))
    style.shadow = max(1, int(2 * scale))
    style.borderstyle = 1
    style.alignment = pysubs2.Alignment.BOTTOM_CENTER
    style.marginv = int((64 if not shorts else 420) * scale)
    style.marginl = style.marginr = int((120 if not shorts else 60) * scale)
    return style


def group_words(words: list[Word], max_words: int,
                max_duration: float) -> list[list[Word]]:
    """Split words into caption lines at punctuation, pauses, or limits."""
    lines: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        if cur:
            gap = w.s - cur[-1].e
            too_long = (len(cur) >= max_words
                        or w.e - cur[0].s > max_duration
                        or gap > 0.8)
            if too_long or PUNCT_BREAK.search(cur[-1].w):
                lines.append(cur)
                cur = []
        cur.append(w)
    if cur:
        lines.append(cur)
    return lines


def build_ass(transcript: Transcript, edl: EDL, out: Path, *,
              width: int, height: int, max_words: int = 6,
              max_duration: float = 4.0, shorts: bool = False,
              brand: dict | None = None,
              edited_window: tuple[float, float] | None = None,
              to_final=None) -> Path:
    """Write an .ass file with captions on the edited timeline.

    `edited_window` (start, end) restricts + rebases captions for shorts clips.
    `to_final` optionally maps edited time to the final timeline (card shifts).
    """
    to_final = to_final or (lambda t: t)
    subs = pysubs2.SSAFile()
    subs.info["PlayResX"] = str(width)
    subs.info["PlayResY"] = str(height)
    subs.styles["Default"] = caption_style(width, height, shorts=shorts,
                                           brand=brand)

    kept_words = [w for w in transcript.all_words()
                  if master_to_edited((w.s + w.e) / 2, edl) is not None]

    for line in group_words(kept_words, max_words, max_duration):
        start = master_to_edited((line[0].s + line[0].e) / 2, edl)
        end = master_to_edited((line[-1].s + line[-1].e) / 2, edl)
        if start is None or end is None:
            continue
        start, end = to_final(start), to_final(end)
        end = max(end, start + 0.4)
        if edited_window:
            a, b = edited_window
            if end < a or start > b:
                continue
            start, end = max(start, a) - a, min(end, b) - a
        text = " ".join(w.w for w in line).strip()
        if not text:
            continue
        subs.events.append(pysubs2.SSAEvent(
            start=int(start * 1000), end=int(end * 1000), text=text))

    subs.events.sort(key=lambda e: e.start)
    # avoid overlapping events (previous line lingering over the next)
    for prev, nxt in zip(subs.events, subs.events[1:]):
        if prev.end > nxt.start:
            prev.end = nxt.start
    out.parent.mkdir(parents=True, exist_ok=True)
    subs.save(str(out))
    return out
