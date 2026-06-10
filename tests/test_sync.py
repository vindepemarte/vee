"""Sync offset recovery from synthetic audio with a known lag."""
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from engine.render.sync import correlate_offset

RATE = 8000


def _speechlike(seconds: float, seed: int = 7) -> np.ndarray:
    """Noise bursts with silences — enough envelope structure to correlate."""
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    x = np.zeros(n, dtype=np.float32)
    t = 0
    while t < n:
        burst = int(rng.uniform(0.2, 0.9) * RATE)
        gap = int(rng.uniform(0.1, 0.7) * RATE)
        x[t:t + burst] = rng.normal(0, 0.3, min(burst, n - t)).astype(np.float32)
        t += burst + gap
    return x


@pytest.mark.parametrize("true_offset", [1.7, -0.8, 0.0])
def test_offset_recovered(tmp_path: Path, true_offset: float):
    master = _speechlike(20)
    pad = int(abs(true_offset) * RATE)
    if true_offset >= 0:
        # other track contains master content starting at +true_offset
        other = np.concatenate([np.zeros(pad, dtype=np.float32), master])
    else:
        other = master[pad:]

    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    sf.write(a, master, RATE)
    sf.write(b, other, RATE)

    offset, conf = correlate_offset(a, b)
    assert offset == pytest.approx(true_offset, abs=0.03)
    assert conf > 0.5
