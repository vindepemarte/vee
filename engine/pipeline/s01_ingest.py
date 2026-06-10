"""S01 — Ingest: classify input files, probe metadata, compute sync offsets."""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path  # noqa: F401  (used for relative path rewrite)

from ..context import PipelineContext
from ..media import AUDIO_EXTS, VIDEO_EXTS, extract_audio_wav, probe
from ..models import MediaInfo, MediaRole, ProjectInputs, SyncOffsets
from ..render.sync import correlate_offset

log = logging.getLogger("vee.ingest")

STAGE = "ingest"

SCREEN_HINTS = ("screen", "screenrecording", "screen_recording", "display", "desktop")
CAMERA_HINTS = ("camera", "cam", "webcam", "face", "facecam")
VOICE_HINTS = ("voice", "mic", "audio", "narration", "vo")

MIN_SYNC_CONFIDENCE = 0.30


class IngestError(RuntimeError):
    pass


def _candidates(root: Path) -> list[Path]:
    return sorted(
        p for p in root.iterdir()
        if p.is_file() and not p.name.startswith(".")
        and p.suffix.lower() in VIDEO_EXTS | AUDIO_EXTS
    )


def _classify(files: list[Path]) -> dict[MediaRole, Path]:
    """Filename-convention first, probe-based heuristics as fallback."""
    roles: dict[MediaRole, Path] = {}
    unclaimed: list[Path] = []

    for f in files:
        stem = f.stem.lower()
        if f.suffix.lower() in AUDIO_EXTS:
            roles.setdefault(MediaRole.VOICE, f)
        elif any(h in stem for h in SCREEN_HINTS):
            roles.setdefault(MediaRole.SCREEN, f)
        elif any(h in stem for h in CAMERA_HINTS):
            roles.setdefault(MediaRole.CAMERA, f)
        else:
            unclaimed.append(f)

    if MediaRole.SCREEN not in roles and unclaimed:
        # Heuristic: the screen recording is the highest-resolution video;
        # camera footage is usually 16:9 <= 1080p, screens often >= 2x scale.
        probed = [(p, probe(p)) for p in unclaimed]
        probed.sort(key=lambda t: (t[1]["width"] or 0) * (t[1]["height"] or 0),
                    reverse=True)
        roles[MediaRole.SCREEN] = probed[0][0]
        unclaimed = [p for p, _ in probed[1:]]

    if MediaRole.CAMERA not in roles and unclaimed:
        roles[MediaRole.CAMERA] = unclaimed[0]

    return roles


def run(ctx: PipelineContext) -> None:
    root = ctx.paths.root
    files = _candidates(root)
    if not files:
        raise IngestError(f"no media files found in {root}")

    ctx.progress(STAGE, 0.1, "classifying files")
    roles = _classify(files)
    if MediaRole.SCREEN not in roles:
        raise IngestError("could not identify a screen recording (required)")

    infos: dict[MediaRole, MediaInfo] = {}
    for role, path in roles.items():
        meta = probe(path)
        if role in (MediaRole.SCREEN, MediaRole.CAMERA) and not meta["has_video"]:
            raise IngestError(f"{role}: {path.name} has no video stream")
        infos[role] = MediaInfo(
            path=path, role=role,
            duration_s=meta["duration_s"], width=meta["width"],
            height=meta["height"], fps=meta["fps"],
            has_audio=meta["has_audio"],
            audio_sample_rate=meta["audio_sample_rate"],
        )

    screen = infos[MediaRole.SCREEN]
    camera = infos.get(MediaRole.CAMERA)
    voice = infos.get(MediaRole.VOICE)

    # Master audio: dedicated voice file wins; else the screen recording audio.
    if voice is None and not screen.has_audio:
        raise IngestError(
            "no usable audio: screen recording is silent and no voice file given")
    master_role = MediaRole.VOICE if voice else MediaRole.SCREEN

    ctx.progress(STAGE, 0.4, "computing sync offsets")
    sync = _compute_sync(ctx, screen, camera, voice, master_role)

    notes_file = root / "notes.md"
    # store paths relative to the project root: the folder gets renamed
    # (_processing/_done/...) and absolute paths would go stale
    for info in (screen, camera, voice):
        if info is not None:
            info.path = Path(info.path.name)
    inputs = ProjectInputs(
        screen=screen, camera=camera, voice=voice,
        notes=notes_file.read_text() if notes_file.exists() else None,
        sync=sync,
    )
    ctx.save("inputs", ctx.paths.inputs_json, inputs)

    # Footage length drives all ETA predictions.
    ctx.reporter.set_footage_minutes(screen.duration_s / 60.0)
    log.info("ingest: screen=%s camera=%s voice=%s master=%s offsets(screen=%.3fs camera=%s conf=%.2f)",
             screen.path.name,
             camera.path.name if camera else None,
             voice.path.name if voice else None,
             master_role,
             sync.screen_s,
             f"{sync.camera_s:.3f}s" if sync.camera_s is not None else None,
             sync.confidence)


def _compute_sync(ctx: PipelineContext, screen: MediaInfo,
                  camera: MediaInfo | None, voice: MediaInfo | None,
                  master_role: MediaRole) -> SyncOffsets:
    """Cross-correlate each non-master track against the master audio."""
    confidence = 1.0
    screen_off = 0.0
    camera_off: float | None = None

    with tempfile.TemporaryDirectory(prefix="vee_sync_") as td:
        tmp = Path(td)

        def wav_of(info: MediaInfo) -> Path:
            out = tmp / f"{info.role}.wav"
            extract_audio_wav(info.path, out, sample_rate=8000)
            return out

        master_info = voice if master_role == MediaRole.VOICE else screen
        master_wav = wav_of(master_info)

        if master_role == MediaRole.VOICE:
            if screen.has_audio:
                screen_off, c1 = correlate_offset(master_wav, wav_of(screen))
                confidence = min(confidence, c1)
            else:
                # No reference audio on screen: assume simultaneous start.
                screen_off, confidence = 0.0, 0.0

        if camera is not None:
            if camera.has_audio:
                camera_off, c2 = correlate_offset(master_wav, wav_of(camera))
                confidence = min(confidence, c2)
            else:
                camera_off = screen_off  # assume camera started with screen

    if confidence < MIN_SYNC_CONFIDENCE:
        log.warning("sync confidence is low (%.2f) — offsets may be unreliable",
                    confidence)
    return SyncOffsets(master=master_role, screen_s=screen_off,
                       camera_s=camera_off, confidence=confidence)
