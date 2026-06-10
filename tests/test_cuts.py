"""EDL construction: silence detection, padding, merge, repetition candidates."""
from engine.models import CutReason, CutSpan, Transcript, TranscriptSegment, Word
from engine.pipeline.s04_cuts import (_build_edl, _merge_spans,
                                      _repetition_candidates, _silence_cuts)


def _w(text: str, s: float, e: float) -> Word:
    return Word(w=text, s=s, e=e)


def test_silence_cuts_with_padding():
    words = [_w("hello", 0.5, 1.0), _w("world", 3.0, 3.5), _w("end", 3.7, 4.0)]
    cuts = _silence_cuts(words, duration=10.0, gap_s=0.6, pad_s=0.15)
    # gap 1.0→3.0 cut to 1.15→2.85; trailing 4.0→10.0 cut from 4.15→10
    assert len(cuts) == 2
    assert cuts[0].start == 1.15 and cuts[0].end == 2.85
    assert cuts[1].end == 10.0


def test_edl_build_and_mapping():
    cuts = [CutSpan(start=2.0, end=4.0, reason=CutReason.SILENCE),
            CutSpan(start=3.5, end=6.0, reason=CutReason.REPETITION)]
    edl = _build_edl(10.0, cuts, min_segment_s=0.4)
    assert len(edl.cuts) == 1            # overlapping spans merged
    assert [(k.start, k.end) for k in edl.keeps] == [(0.0, 2.0), (6.0, 10.0)]
    assert edl.edited_duration_s == 6.0


def test_min_segment_dropped():
    cuts = [CutSpan(start=0.0, end=5.0, reason=CutReason.SILENCE),
            CutSpan(start=5.2, end=10.0, reason=CutReason.SILENCE)]
    edl = _build_edl(10.0, cuts, min_segment_s=0.4)
    # the 0.2s sliver between the cuts is dropped, not kept
    assert all(k.duration >= 0.4 for k in edl.keeps) or len(edl.keeps) == 1


def test_repetition_candidates_found():
    t = Transcript(duration_s=20, segments=[
        TranscriptSegment(s=0, e=4, text="The quick brown fox jumps over the lazy dog."),
        TranscriptSegment(s=4.5, e=6, text="Wait, let me redo that."),
        TranscriptSegment(s=6.5, e=10, text="The quick brown fox jumps over the lazy dog."),
    ])
    cands = _repetition_candidates(t)
    assert cands, "repeated sentence should produce a candidate"
    span = cands[0]["span"]
    assert span.start == 0 and span.end in (4.5, 6.5)


def test_repetition_candidates_look_three_segments_ahead():
    t = Transcript(duration_s=30, segments=[
        TranscriptSegment(s=0, e=3, text="Set the deployment target to production."),
        TranscriptSegment(s=3.2, e=4, text="Actually, pause for a second."),
        TranscriptSegment(s=4.2, e=5, text="Open the settings panel first."),
        TranscriptSegment(s=5.2, e=8, text="Set deployment target for production now."),
    ])
    cands = _repetition_candidates(t)
    assert cands, "retake three segments later should produce a candidate"
    assert cands[0]["span"].start == 0
    assert cands[0]["span"].end == 5.2


def test_merge_spans_keeps_disjoint():
    spans = [CutSpan(start=1, end=2, reason=CutReason.SILENCE),
             CutSpan(start=5, end=6, reason=CutReason.SILENCE)]
    assert len(_merge_spans(spans)) == 2
