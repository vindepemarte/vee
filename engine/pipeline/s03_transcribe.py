"""S03 — WhisperX transcription with word-level timestamps.

Outputs:
  work/transcript.json   — full Transcript model (word timestamps)
  work/takes_packed.md   — compact pack the LLM stages read (video-use style)
"""
from __future__ import annotations

import gc
import logging
import os

# fully local pipeline: kill library telemetry before heavy imports
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")

from ..context import PipelineContext
from ..models import Transcript, TranscriptSegment, Word

log = logging.getLogger("vee.transcribe")

STAGE = "transcribe"


def run(ctx: PipelineContext) -> None:
    import whisperx  # heavy import deferred

    cfg = ctx.cfg.asr
    audio_path = str(ctx.paths.voice_enhanced)
    duration = (ctx.inputs.voice or ctx.inputs.screen).duration_s

    ctx.progress(STAGE, 0.05, f"loading whisper {cfg.model}")
    model = whisperx.load_model(cfg.model, device=cfg.device,
                                compute_type=cfg.compute_type,
                                language=cfg.language)
    audio = whisperx.load_audio(audio_path)

    ctx.progress(STAGE, 0.15, "transcribing")
    result = model.transcribe(audio, batch_size=cfg.batch_size,
                              language=cfg.language)
    del model
    gc.collect()

    ctx.progress(STAGE, 0.70, "aligning word timestamps")
    align_model, meta = whisperx.load_align_model(
        language_code=result["language"], device=cfg.device)
    aligned = whisperx.align(result["segments"], align_model, meta, audio,
                             cfg.device, return_char_alignments=False)
    del align_model
    gc.collect()

    ctx.progress(STAGE, 0.92, "writing transcript")
    transcript = _to_transcript(aligned, result.get("language", cfg.language),
                                duration)
    ctx.save("transcript", ctx.paths.transcript_json, transcript)
    ctx.paths.takes_packed.write_text(build_pack(transcript))
    log.info("transcribe: %d segments, %d words",
             len(transcript.segments), len(transcript.all_words()))


def _to_transcript(aligned: dict, language: str, duration: float) -> Transcript:
    segments: list[TranscriptSegment] = []
    for seg in aligned.get("segments", []):
        words: list[Word] = []
        for w in seg.get("words", []):
            # whisperx omits timestamps for un-alignable tokens (digits etc.);
            # inherit neighbors so every word keeps a usable span.
            if "start" not in w or "end" not in w:
                if words:
                    w = {"word": w["word"], "start": words[-1].e, "end": words[-1].e}
                else:
                    w = {"word": w["word"], "start": seg["start"], "end": seg["start"]}
            words.append(Word(w=w["word"].strip(), s=float(w["start"]),
                              e=float(w["end"])))
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        segments.append(TranscriptSegment(
            s=float(seg["start"]), e=float(seg["end"]), text=text, words=words))
    return Transcript(language=language, duration_s=duration, segments=segments)


def build_pack(t: Transcript) -> str:
    """Compact transcript pack: one line per segment, [start-end] text."""
    lines = ["# Transcript pack", "",
             f"duration: {t.duration_s:.2f}s  segments: {len(t.segments)}", ""]
    for seg in t.segments:
        lines.append(f"[{seg.s:07.2f}-{seg.e:07.2f}] {seg.text}")
    return "\n".join(lines) + "\n"
