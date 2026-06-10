"""S04 — Cut detection: silences, fillers, repetitions/false starts → EDL.

Deterministic-first, LLM-second:
  1. silence cuts from inter-word gaps (pure math)
  2. isolated filler words (um / uh / erm)
  3. repetition & false-start CANDIDATES via fuzzy text matching, then
     adjudicated by Gemma (keep the later, better take)
All timestamps are in the master timebase.
"""
from __future__ import annotations

import logging
import re
from typing import Literal

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from ..context import PipelineContext
from ..llm.client import LLMError, OllamaClient
from ..models import EDL, CutReason, CutSpan, KeepSegment, Transcript, Word

log = logging.getLogger("vee.cuts")

STAGE = "cuts"

FILLER_RE = re.compile(r"^(u+m+|u+h+|e+r+m*|h+m+)[.,!?]*$", re.I)
RETAKE_MARKERS = re.compile(
    r"\b(let me (redo|try) that|wait,? (no|wrong)|scratch that|"
    r"sorry,? (let me|i)|start (over|again)|one more time)\b", re.I)
SIMILARITY_THRESHOLD = 70


# ------------------------------------------------------------------ LLM schema

class CutDecision(BaseModel):
    candidate_id: int
    action: Literal["cut", "keep"]
    reason: str = ""


class CutDecisions(BaseModel):
    decisions: list[CutDecision] = Field(default_factory=list)


SYSTEM_PROMPT = """\
You are a professional video editor reviewing a screencast transcript.
You receive CANDIDATE cuts where the speaker repeated themselves, restarted a
sentence, or made a mistake. For each candidate decide:
- "cut": remove the earlier/broken take (the candidate span). Choose this when
  the text is repeated or restarted and the LATER take is the one to keep.
- "keep": the apparent repetition is intentional (emphasis, recap, list of
  similar items, deliberate repetition for teaching).
Default to "cut" for clear retakes. Reply for EVERY candidate id."""


def run(ctx: PipelineContext) -> None:
    t = ctx.transcript
    cfg = ctx.cfg.cuts
    words = t.all_words()
    if not words:
        raise RuntimeError("transcript has no words — cannot build EDL")

    ctx.progress(STAGE, 0.1, "detecting silences")
    cuts: list[CutSpan] = _silence_cuts(words, t.duration_s, cfg.silence_gap_s,
                                        cfg.pad_s)
    ctx.progress(STAGE, 0.25, "detecting filler words")
    cuts += _filler_cuts(words)

    ctx.progress(STAGE, 0.35, "finding repeated takes")
    candidates = _repetition_candidates(t)
    log.info("cuts: %d silence/filler cuts, %d repetition candidates",
             len(cuts), len(candidates))

    if candidates and cfg.llm_adjudication:
        ctx.progress(STAGE, 0.45, f"AI reviewing {len(candidates)} retake candidates")
        try:
            cuts += _adjudicate(ctx, candidates)
        except LLMError as e:
            # Fail-safe: auto-cut only the highest-confidence candidates.
            log.warning("LLM adjudication failed (%s); falling back to "
                        "high-confidence auto-cuts", e)
            cuts += [c["span"] for c in candidates if c["score"] >= 88]
    elif candidates:
        cuts += [c["span"] for c in candidates if c["score"] >= 88]

    ctx.progress(STAGE, 0.85, "building edit decision list")
    edl = _build_edl(t.duration_s, cuts, cfg.min_segment_s)
    ctx.save("edl", ctx.paths.edl_json, edl)
    log.info("cuts: %.1fs -> %.1fs (%d keeps, %d cuts)",
             edl.source_duration_s, edl.edited_duration_s,
             len(edl.keeps), len(edl.cuts))


# ------------------------------------------------------------------ detectors

def _silence_cuts(words: list[Word], duration: float, gap_s: float,
                  pad_s: float) -> list[CutSpan]:
    cuts: list[CutSpan] = []

    def add(a: float, b: float, where: str) -> None:
        start, end = a + pad_s, b - pad_s
        if end - start > 0.05:
            cuts.append(CutSpan(start=start, end=end, reason=CutReason.SILENCE,
                                detail=where))

    if words[0].s > gap_s:
        add(0.0 - pad_s, words[0].s, "leading silence")  # trim from t=0
        cuts[-1].start = 0.0
    for prev, nxt in zip(words, words[1:]):
        if nxt.s - prev.e > gap_s:
            add(prev.e, nxt.s, f"pause after “{prev.w}”")
    if duration - words[-1].e > gap_s:
        add(words[-1].e, duration + pad_s, "trailing silence")
        cuts[-1].end = duration
    return cuts


def _filler_cuts(words: list[Word]) -> list[CutSpan]:
    cuts = []
    for w in words:
        if FILLER_RE.match(w.w) and (w.e - w.s) >= 0.15:
            cuts.append(CutSpan(start=max(w.s - 0.04, 0), end=w.e + 0.04,
                                reason=CutReason.FILLER, detail=w.w))
    return cuts


def _repetition_candidates(t: Transcript) -> list[dict]:
    """Find likely retakes: similar adjacent segments or explicit markers.

    A candidate proposes cutting from the start of the EARLIER take to the
    start of the LATER take (i.e. drop the broken attempt, keep the redo).
    """
    cands: list[dict] = []
    segs = t.segments
    for i in range(len(segs) - 1):
        a = segs[i]
        # compare against the next two segments (retakes can skip a beat)
        for j in (i + 1, i + 2):
            if j >= len(segs):
                break
            b = segs[j]
            score = fuzz.token_set_ratio(a.text.lower(), b.text.lower())
            prefix = fuzz.partial_ratio(a.text.lower()[:60], b.text.lower()[:60])
            marker = bool(RETAKE_MARKERS.search(a.text) or
                          (j == i + 1 and RETAKE_MARKERS.search(b.text[:40])))
            if score >= SIMILARITY_THRESHOLD or prefix >= 85 or marker:
                cands.append({
                    "id": len(cands),
                    "score": max(score, prefix),
                    "earlier": a.text, "later": b.text,
                    "span": CutSpan(
                        start=a.s, end=b.s,
                        reason=CutReason.REPETITION if score >= SIMILARITY_THRESHOLD
                        else CutReason.FALSE_START,
                        detail=f"retake of “{a.text[:60]}…”"),
                })
                break
    return cands


def _adjudicate(ctx: PipelineContext, candidates: list[dict]) -> list[CutSpan]:
    client = OllamaClient(ctx.cfg.ollama)
    lines = []
    for c in candidates:
        lines.append(
            f"candidate_id={c['id']} similarity={c['score']}\n"
            f"  EARLIER take [{c['span'].start:.1f}s→{c['span'].end:.1f}s]: {c['earlier']}\n"
            f"  LATER take: {c['later']}")
    user = ("Transcript excerpt context is the speaker's screencast narration.\n"
            "Candidates:\n\n" + "\n\n".join(lines)
            + "\n\nDecide cut/keep for every candidate_id.")
    result = client.structured(CutDecisions, system=SYSTEM_PROMPT, user=user,
                               temperature=0.1)
    client.unload()

    by_id = {c["id"]: c for c in candidates}
    spans: list[CutSpan] = []
    decided: set[int] = set()
    for d in result.decisions:
        if d.candidate_id in by_id and d.action == "cut":
            span = by_id[d.candidate_id]["span"]
            span.detail += f" — {d.reason}" if d.reason else ""
            spans.append(span)
        decided.add(d.candidate_id)
    # Anything the model forgot: cut only if very confident textually.
    for c in candidates:
        if c["id"] not in decided and c["score"] >= 88:
            spans.append(c["span"])
    return spans


# ------------------------------------------------------------------ EDL build

def _build_edl(duration: float, cuts: list[CutSpan],
               min_segment_s: float) -> EDL:
    merged = _merge_spans(cuts)
    keeps: list[KeepSegment] = []
    cursor = 0.0
    for span in merged:
        if span.start - cursor >= min_segment_s:
            keeps.append(KeepSegment(id=len(keeps), start=cursor, end=span.start))
        cursor = max(cursor, span.end)
    if duration - cursor >= min_segment_s:
        keeps.append(KeepSegment(id=len(keeps), start=cursor, end=duration))
    if not keeps:  # degenerate: everything was cut — keep the full video
        keeps = [KeepSegment(id=0, start=0.0, end=duration)]
        merged = []
    return EDL(keeps=keeps, cuts=merged, source_duration_s=duration,
               edited_duration_s=sum(k.duration for k in keeps))


def _merge_spans(cuts: list[CutSpan]) -> list[CutSpan]:
    if not cuts:
        return []
    cuts = sorted(cuts, key=lambda c: c.start)
    merged = [cuts[0].model_copy()]
    for c in cuts[1:]:
        last = merged[-1]
        if c.start <= last.end + 0.01:
            last.end = max(last.end, c.end)
            if c.reason != last.reason:
                last.detail = (last.detail + "; " + c.detail).strip("; ")
        else:
            merged.append(c.model_copy())
    return merged
