"""Spectral-Doppler trace extraction.

Per spectrogram column x:

    v_i    = (baseline_row - i) * cm_s_per_px          # cm/s, + above baseline
    I_i    = intensity, background-subtracted, thresholded at the noise floor
    TAMean = sum(I_i * v_i) / sum(I_i)                 # intensity-weighted mean
    TAMAX  = v at the outermost i above threshold      # envelope

Sign is preserved: rows below the baseline are negative (retrograde) velocity.
The noise floor is estimated per column (gain varies across acquisitions), and
the wall-filter dead-band around the baseline is excluded so blanked low
velocities don't drag the mean.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import ScanScaling


@dataclass
class SpectrumTrace:
    tamean_cm_s: np.ndarray      # (W,) intensity-weighted mean velocity
    tamax_cm_s: np.ndarray       # (W,) envelope (peak) velocity
    baseline_row: int
    valid: np.ndarray            # (W,) bool: column had signal above noise


def find_baseline_row(strip: np.ndarray, hint: Optional[int] = None) -> int:
    """Locate the zero-velocity baseline row.

    Vevo draws a bright horizontal baseline across the spectrum. It shows up as
    the row with the largest mean intensity and a strong horizontal extent.
    A hint from the .vxml (ReferencePixelY0) overrides the search.
    """
    if hint is not None and 0 <= hint < strip.shape[0]:
        return int(hint)
    row_mean = strip.mean(axis=1)
    # Prefer bright, near-continuous rows: weight by fraction of bright pixels.
    bright_frac = (strip > np.percentile(strip, 90)).mean(axis=1)
    score = row_mean * (0.5 + bright_frac)
    return int(np.argmax(score))


def _dead_band(baseline_row: int, height: int, s: ScanScaling,
               dead_cm_s: float = 3.0) -> slice:
    """Rows within +/- dead_cm_s of baseline are wall-filter-blanked."""
    if not s.cm_s_per_px:
        half = max(1, height // 60)
    else:
        half = max(1, int(round(dead_cm_s / s.cm_s_per_px)))
    lo = max(0, baseline_row - half)
    hi = min(height, baseline_row + half + 1)
    return slice(lo, hi)


def extract_trace(strip: np.ndarray, s: ScanScaling,
                  noise_pct: float = 96.0,
                  suppress_dead_band: bool = True) -> SpectrumTrace:
    """Extract TAMean / TAMAX per column from a grayscale spectrogram strip.

    strip: (H, W) grayscale, color already removed (imageio.gray_no_color).
    """
    H, W = strip.shape
    baseline = find_baseline_row(strip, s.baseline_row)

    rows = np.arange(H)
    v_axis = (baseline - rows) * s.cm_s_per_px            # cm/s, signed
    v_axis *= s.angle_correction                           # 1.0 if pre-corrected

    I = strip.astype(np.float32)

    # Per-column noise floor: high percentile of the column, so speckle is
    # removed but the signal band survives. Robust to gain differences.
    thr = np.percentile(I, noise_pct, axis=0, keepdims=True)
    Ith = np.where(I > thr, I - thr, 0.0)

    if suppress_dead_band:
        db = _dead_band(baseline, H, s)
        Ith[db, :] = 0.0

    weight = Ith.sum(axis=0)
    valid = weight > 0

    with np.errstate(invalid="ignore", divide="ignore"):
        tamean = np.where(valid,
                          (Ith * v_axis[:, None]).sum(axis=0) / np.maximum(weight, 1e-9),
                          0.0)

    # Envelope: outermost row above threshold, measured from the baseline on
    # whichever side carries the signal for that column.
    hit = Ith > 0
    above = hit.copy()
    above[baseline:, :] = False
    below = hit.copy()
    below[:baseline, :] = False

    top_idx = np.where(above.any(axis=0), _first_true(above), baseline)
    bot_idx = np.where(below.any(axis=0), _last_true(below), baseline)
    # pick the side with larger |velocity|
    v_top = v_axis[top_idx]
    v_bot = v_axis[bot_idx]
    tamax = np.where(np.abs(v_top) >= np.abs(v_bot), v_top, v_bot)
    tamax = np.where(valid, tamax, 0.0)

    return SpectrumTrace(tamean_cm_s=tamean, tamax_cm_s=tamax,
                         baseline_row=baseline, valid=valid)


def _first_true(mask: np.ndarray) -> np.ndarray:
    """Row index of the first True per column (0 if none)."""
    return np.argmax(mask, axis=0)


def _last_true(mask: np.ndarray) -> np.ndarray:
    """Row index of the last True per column (0 if none)."""
    flipped = mask[::-1, :]
    idx = np.argmax(flipped, axis=0)
    return mask.shape[0] - 1 - idx
