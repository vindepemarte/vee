"""Audio cross-correlation sync between screen / camera / voice tracks.

We compute, for each pair (master, other), the lag that maximizes the
cross-correlation of their amplitude envelopes. Offsets follow the
convention in models.SyncOffsets: source_t = master_t + offset_s.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from ..media import load_wav_mono

ENVELOPE_RATE = 100   # Hz — envelope resolution of 10ms
ANALYSIS_RATE = 8000  # Hz — decode rate before envelope extraction
MAX_ANALYSIS_S = 600  # use at most the first 10 minutes for correlation


def _envelope(x: np.ndarray, rate: int) -> np.ndarray:
    """RMS envelope at ENVELOPE_RATE Hz, normalized."""
    hop = rate // ENVELOPE_RATE
    n = (len(x) // hop) * hop
    if n == 0:
        return np.zeros(1, dtype=np.float32)
    frames = x[:n].reshape(-1, hop)
    env = np.sqrt((frames ** 2).mean(axis=1))
    env -= env.mean()
    std = env.std()
    return env / std if std > 1e-9 else env


def correlate_offset(master_audio: Path, other_audio: Path) -> tuple[float, float]:
    """Return (offset_s, confidence).

    offset_s such that: other_t = master_t + offset_s.
    confidence is the normalized correlation peak (0..1-ish).
    """
    a, rate = load_wav_mono(master_audio, ANALYSIS_RATE)
    b, _ = load_wav_mono(other_audio, ANALYSIS_RATE)
    a = a[: MAX_ANALYSIS_S * rate]
    b = b[: MAX_ANALYSIS_S * rate]
    ea, eb = _envelope(a, rate), _envelope(b, rate)

    # cross-correlate: c[k] = sum_t ea[t] * eb[t + k - (len(eb)-1)]
    c = fftconvolve(ea, eb[::-1], mode="full")
    k = int(np.argmax(c))
    lag = k - (len(eb) - 1)   # samples (at ENVELOPE_RATE) eb must shift right
    # lag > 0 means eb starts LATER relative to ea content:
    # ea[t] aligns with eb[t - lag]  =>  other_t = master_t - lag/RATE... careful:
    # ea[t] ~ eb[t - lag]  =>  for content at master_t, other position = master_t - lag/rate
    offset_s = -lag / ENVELOPE_RATE

    denom = np.sqrt((ea ** 2).sum() * (eb ** 2).sum())
    confidence = float(c[k] / denom) if denom > 1e-9 else 0.0
    return float(offset_s), max(0.0, min(1.0, confidence))
