"""End-to-end pipeline test on the synthetic fixture (slow, ~2-4 min).

Requires: ffmpeg with libass (~/.vee/bin or PATH), macOS `say`, whisperx.
LLM adjudication degrades gracefully if the local provider is down, so the test only
asserts the deterministic guarantees (pauses cut, sync preserved).
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from engine.config import Config
from engine.pipeline.s10_qc import _stream_durations
from engine.runner import RunOutcome, run_project
from tests.fixtures import CAMERA_LEAD_S, build_fixture

pytestmark = pytest.mark.skipif(
    shutil.which("say") is None, reason="needs macOS `say` for TTS fixture")


@pytest.fixture(scope="module")
def cfg(tmp_path_factory) -> Config:
    root = tmp_path_factory.mktemp("projects")
    cfg_file = root / "config.yaml"
    cfg_file.write_text(f"""
projects_dir: {root}
direction:
  enabled: false
shorts:
  enabled: false
qc:
  llm_spot_check: false
""")
    return Config.load(cfg_file)


@pytest.mark.timeout(900)
def test_pipeline_end_to_end(cfg: Config):
    project = cfg.projects_dir / "e2e_undone"
    fx = build_fixture(project)

    result = run_project(project, cfg)
    assert result.outcome == RunOutcome.DONE, result.error
    out = result.root / "output"

    # deliverables exist
    final = out / "final_youtube.mp4"
    assert final.exists()
    assert (out / "edited_transcribed_video.md").exists()
    assert (out / "metadata.md").exists()

    # camera sync offset recovered
    inputs = json.loads((result.root / "work" / "inputs.json").read_text())
    assert inputs["sync"]["camera_s"] == pytest.approx(CAMERA_LEAD_S, abs=0.05)

    # pauses were cut: edited noticeably shorter than source
    edl = json.loads((result.root / "work" / "edl.json").read_text())
    assert edl["edited_duration_s"] < edl["source_duration_s"] - 4.0
    reasons = {c["reason"] for c in edl["cuts"]}
    assert "silence" in reasons

    # final video/audio streams match each other and the render plan
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(final)], capture_output=True, text=True)
    plan = json.loads((result.root / "work" / "render_plan.json").read_text())
    assert float(probe.stdout.strip()) == pytest.approx(
        plan["edited_duration"], abs=0.75)
    video_dur, audio_dur = _stream_durations(final)
    assert video_dur is not None and audio_dur is not None
    assert video_dur == pytest.approx(audio_dur, abs=0.05)
    assert video_dur == pytest.approx(plan["edited_duration"], abs=0.05)
    assert audio_dur == pytest.approx(plan["edited_duration"], abs=0.05)
