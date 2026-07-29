"""Vessel diameter from the B-mode panel.

Follows the FloWave.US edge-detection idea (gradient of a Gaussian-smoothed
image locates the near/far intima-lumen boundaries) but adds two things the
Vevo data forces on us:

  1. Color-Doppler masking. Every acquisition in this study has color painted
     over the lumen and near wall, so raw Canny would trace the color blob, not
     the intima. imageio.gray_no_color removes color before gradients.
  2. Dynamic-programming wall continuity. Speckle dropout blows up a single
     column; a DP pass penalises column-to-column jumps so each wall stays a
     continuous curve.

Diameter enters flow squared, so a 5% diameter error is a 10% flow error. This
is the dominant error term and the one Vevo's color-on protocol compromises;
BMode.py provides a fallback single-value diameter from a clean B-mode clip.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import ScanScaling
from .filters import savgol, smooth
from .imageio import color_doppler_mask, gray_no_color


@dataclass
class DiameterResult:
    diameter_cm: float
    near_wall: np.ndarray        # (W,) row of near wall per column
    far_wall: np.ndarray         # (W,) row of far wall per column
    per_column_cm: np.ndarray    # (W,) diameter per column
    valid_fraction: float        # fraction of columns with a plausible wall pair


def _dp_track(score: np.ndarray, jump_penalty: float = 2.0,
              max_jump: int = 2) -> np.ndarray:
    """Viterbi-style continuous path maximising `score` along axis 0 per column.

    score: (H, W). Returns (W,) row indices, one per column, penalising large
    row changes between adjacent columns.
    """
    H, W = score.shape
    cost = -score.copy()
    back = np.zeros((H, W), dtype=np.int32)
    shifts = np.arange(-max_jump, max_jump + 1)

    for x in range(1, W):
        prev = cost[:, x - 1]
        best = np.full(H, np.inf)
        arg = np.zeros(H, dtype=np.int32)
        for s in shifts:
            shifted = np.roll(prev, s) + jump_penalty * abs(s)
            if s > 0:
                shifted[:s] = np.inf
            elif s < 0:
                shifted[s:] = np.inf
            better = shifted < best
            best[better] = shifted[better]
            arg[better] = s
        cost[:, x] += best
        back[:, x] = arg

    path = np.zeros(W, dtype=np.int32)
    path[-1] = int(np.argmin(cost[:, -1]))
    for x in range(W - 1, 0, -1):
        path[x - 1] = np.clip(path[x] - back[path[x], x], 0, H - 1)
    return path


def measure_diameter(bmode_rgb: np.ndarray, s: ScanScaling,
                     smooth_sigma: float = 2.0,
                     subpixel: bool = True) -> DiameterResult:
    """Measure lumen diameter over a B-mode ROI (RGB, color overlay possible)."""
    if s.cm_per_px is None:
        raise ValueError("cm_per_px required for diameter (set from .vxml)")

    gray = gray_no_color(bmode_rgb, fill="interp").astype(np.float32)
    img = smooth_columns(gray, smooth_sigma)

    grad = np.gradient(img, axis=0)                  # + = dark->bright going down

    # Near wall: strongest positive gradient (lumen below wall above).
    # Far wall:  strongest negative gradient.
    near = _dp_track(grad, jump_penalty=2.0)
    far = _dp_track(-grad, jump_penalty=2.0)

    if subpixel:
        near = _subpixel(grad, near)
        far = _subpixel(-grad, far)

    # Exclude columns where color covered the wall so heavily that the fill is
    # untrustworthy (majority of the vertical extent was colored).
    colored_frac = color_doppler_mask(bmode_rgb).mean(axis=0)
    trustworthy = colored_frac < 0.5

    per_col = (far - near)
    plausible = (per_col > 0) & trustworthy
    per_col_cm = per_col * s.cm_per_px

    diam_cm = float(np.median(per_col_cm[plausible])) if plausible.any() else float("nan")

    return DiameterResult(
        diameter_cm=diam_cm,
        near_wall=near,
        far_wall=far,
        per_column_cm=per_col_cm,
        valid_fraction=float(plausible.mean()),
    )


def smooth_columns(gray: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth each column (depth direction) to stabilise the gradient."""
    out = np.empty_like(gray)
    for x in range(gray.shape[1]):
        out[:, x] = smooth(gray[:, x], sigma)
    return out


def _subpixel(score: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Parabolic refinement of each column's peak row to sub-pixel accuracy."""
    H, W = score.shape
    refined = rows.astype(float)
    for x in range(W):
        i = int(round(rows[x]))
        if 1 <= i < H - 1:
            a, b, c = score[i - 1, x], score[i, x], score[i + 1, x]
            denom = (a - 2 * b + c)
            if abs(denom) > 1e-9:
                refined[x] = i + 0.5 * (a - c) / denom
    return refined


def diameter_time_series(diams_cm: np.ndarray, window: int = 11,
                         order: int = 3) -> np.ndarray:
    """Savitzky-Golay smooth a per-frame diameter series (FloWave settings)."""
    return savgol(np.asarray(diams_cm, dtype=float), window=window, order=order)
