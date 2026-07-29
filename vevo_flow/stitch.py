"""Reassemble a continuous spectrogram from sweeping frames.

The PW display sweeps left->right and wraps at the right edge; consecutive
export frames overlap heavily. To build a continuous velocity time series we
append only the genuinely new columns of each frame, found by normalized
cross-correlation of the incoming strip against the accumulated tail.

Not needed when a single frame already contains the beats of interest (the
Vevo composite shows ~4-5 beats per frame), but required to concatenate frames
into a longer record.
"""

from __future__ import annotations

from typing import List

import numpy as np


def _column_signature(strip: np.ndarray) -> np.ndarray:
    """1-D per-column descriptor used for alignment (mean intensity profile)."""
    sig = strip.mean(axis=0).astype(np.float32)
    sig -= sig.mean()
    n = np.linalg.norm(sig)
    return sig / n if n else sig


def new_columns(prev_tail: np.ndarray, new_strip: np.ndarray,
                max_lag: int | None = None) -> int:
    """Number of trailing columns of new_strip not already in prev_tail.

    Returns the count of genuinely new columns (0 == full overlap / duplicate).
    """
    a = _column_signature(prev_tail)
    b = _column_signature(new_strip)
    W = len(b)
    max_lag = max_lag or W - 1

    best_lag, best_score = 0, -np.inf
    for lag in range(1, min(max_lag, W)):
        overlap = min(len(a), W - lag)
        if overlap < 4:
            break
        score = float(np.dot(a[-overlap:], b[:overlap]))
        if score > best_score:
            best_score, best_lag = score, lag
    return best_lag


def stitch_frames(strips: List[np.ndarray]) -> np.ndarray:
    """Concatenate sweeping spectrogram strips into one wide strip."""
    if not strips:
        raise ValueError("no strips to stitch")
    acc = strips[0]
    for strip in strips[1:]:
        tail = acc[:, -strip.shape[1]:]
        k = new_columns(tail, strip)
        if k <= 0:
            continue
        acc = np.concatenate([acc, strip[:, -k:]], axis=1)
    return acc
