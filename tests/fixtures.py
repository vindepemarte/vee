"""Synthetic test fixture: screen + camera + narration with known defects.

Narration (macOS `say` TTS) contains, with KNOWN timings:
  - a long pause (~2.5s) between sentences
  - a repeated sentence (failed take then redo, with a retake marker)
  - another long pause near the end
Camera starts 1.7s BEFORE the screen recording (lead-in), so the sync stage
must recover offset camera_s ≈ +1.7 relative to the screen-audio master.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

CAMERA_LEAD_S = 1.7
PAUSE_S = 2.5

SENTENCES = [
    "Welcome back to the channel, today we are building a video pipeline.",
    "PAUSE",
    "First we open the terminal and create a new project folder.",
    "The quick brown fox jumps over the lazy dog every single morning.",
    "Wait, let me redo that.",
    "The quick brown fox jumps over the lazy dog every single morning.",
    "PAUSE",
    "And that is how the whole system fits together, thanks for watching.",
]


@dataclass
class Fixture:
    root: Path
    screen: Path
    camera: Path
    narration: Path
    pause_starts: list[float]      # approx, in master (screen) timebase
    repeat_first_take_start: float


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, capture_output=True)


def _say(text: str, out_aiff: Path) -> None:
    _run(["say", "-v", "Samantha", "-o", str(out_aiff), text])


def _dur(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def build_fixture(root: Path) -> Fixture:
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / "_tmp"
    tmp.mkdir(exist_ok=True)

    # 1) narration with known pause positions
    pieces: list[Path] = []
    pause_starts: list[float] = []
    repeat_first_take_start = 0.0
    cursor = 0.0
    seen_fox = False
    for i, sentence in enumerate(SENTENCES):
        if sentence == "PAUSE":
            silence = tmp / f"sil_{i}.wav"
            _run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                  "-i", f"anullsrc=r=22050:cl=mono", "-t", str(PAUSE_S),
                  str(silence)])
            pause_starts.append(cursor)
            pieces.append(silence)
            cursor += PAUSE_S
            continue
        aiff = tmp / f"s_{i}.aiff"
        _say(sentence, aiff)
        wav = tmp / f"s_{i}.wav"
        _run(["ffmpeg", "-y", "-v", "error", "-i", str(aiff),
              "-ar", "22050", "-ac", "1", str(wav)])
        if "quick brown fox" in sentence and not seen_fox:
            repeat_first_take_start = cursor
            seen_fox = True
        pieces.append(wav)
        cursor += _dur(wav)

    narration = root / "_narration_master.wav"
    lst = tmp / "concat.txt"
    lst.write_text("".join(f"file '{p.resolve()}'\n" for p in pieces))
    _run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
          "-i", str(lst), "-ar", "48000", str(narration)])
    total = _dur(narration)

    # 2) screen recording: animated test pattern + narration audio
    screen = root / "screen.mp4"
    _run(["ffmpeg", "-y", "-v", "error",
          "-f", "lavfi", "-i", f"testsrc2=size=1920x1080:rate=30:duration={total:.3f}",
          "-i", str(narration),
          "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
          "-c:a", "aac", "-shortest", str(screen)])

    # 3) camera: different pattern, starts CAMERA_LEAD_S earlier (silence pad)
    camera = root / "camera.mp4"
    cam_audio = tmp / "cam_audio.wav"
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(narration),
          "-af", f"adelay={int(CAMERA_LEAD_S * 1000)}|{int(CAMERA_LEAD_S * 1000)}",
          str(cam_audio)])
    _run(["ffmpeg", "-y", "-v", "error",
          "-f", "lavfi",
          "-i", f"smptehdbars=size=1280x720:rate=30:duration={total + CAMERA_LEAD_S:.3f}",
          "-i", str(cam_audio),
          "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
          "-c:a", "aac", "-shortest", str(camera)])

    for p in tmp.iterdir():
        p.unlink()
    tmp.rmdir()
    narration.unlink()

    return Fixture(root=root, screen=screen, camera=camera, narration=narration,
                   pause_starts=pause_starts,
                   repeat_first_take_start=repeat_first_take_start)


if __name__ == "__main__":
    import sys
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "projects/fixture_undone")
    f = build_fixture(target)
    print(f"fixture at {f.root}; pauses at {f.pause_starts}, "
          f"repeated take at {f.repeat_first_take_start:.1f}s")
