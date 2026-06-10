"""Build the edited audio track in one sample-accurate pass.

Video segments are rendered frame-exact; audio is cut here at the SAME
frame-quantized boundaries from the single enhanced voice file, so the two
timelines are equal by construction — no per-segment codec padding, no drift.
"""
from __future__ import annotations

import shlex
from pathlib import Path

from ..media import run_ffmpeg
from .timeline import CardSegment, FootageSegment, RenderPlan

CHUNK = 40  # segments per ffmpeg invocation (keeps filtergraphs sane)

# event: ("trim", start_s, end_s) from the voice file, or ("silence", dur_s, 0)
Event = tuple[str, float, float]


def events_from_plan(plan: RenderPlan) -> list[Event]:
    events: list[Event] = []
    for seg in plan.segments:
        if isinstance(seg, FootageSegment):
            events.append(("trim", seg.master_start, seg.master_end))
        elif isinstance(seg, CardSegment):
            # match the card's VIDEO length exactly (whole frames)
            frames = max(int(round(seg.duration * plan.fps)), 1)
            events.append(("silence", frames / plan.fps, 0.0))
    return events


def build_edited_audio(voice: Path, events: list[Event], out: Path,
                       workdir: Path) -> Path:
    """Concatenate voice slices + card silences into one 48k mono wav."""
    workdir.mkdir(parents=True, exist_ok=True)
    chunk_files: list[Path] = []
    for ci in range(0, len(events), CHUNK):
        chunk = events[ci:ci + CHUNK]
        target = workdir / f"audio_chunk_{ci // CHUNK:03d}.wav"
        _render_chunk(voice, chunk, target)
        chunk_files.append(target)

    if len(chunk_files) == 1:
        chunk_files[0].replace(out)
        return out
    lst = workdir / "audio_concat.txt"
    lst.write_text("".join(f"file {shlex.quote(str(f.resolve()))}\n"
                           for f in chunk_files))
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(lst),
                "-c", "copy", str(out)])
    for f in chunk_files:
        f.unlink(missing_ok=True)
    return out


def _render_chunk(voice: Path, events: list[Event], out: Path) -> None:
    parts: list[str] = []
    labels: list[str] = []
    for n, (kind, a, b) in enumerate(events):
        if kind == "trim":
            parts.append(f"[0:a]atrim=start={a:.6f}:end={b:.6f},"
                         f"asetpts=PTS-STARTPTS[s{n}]")
        else:
            parts.append(f"aevalsrc=0:d={a:.6f}:s=48000[s{n}]")
        labels.append(f"[s{n}]")
    parts.append("".join(labels) + f"concat=n={len(labels)}:v=0:a=1[out]")
    run_ffmpeg(["-i", str(voice), "-filter_complex", ";".join(parts),
                "-map", "[out]", "-ar", "48000", "-ac", "1",
                "-c:a", "pcm_s16le", str(out)])
