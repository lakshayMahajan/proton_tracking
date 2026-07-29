"""Fallback single-value diameter from a dedicated (color-off) B-mode clip.

Mirrors FloWave.US's BMode.m: when the duplex acquisition has color painted
over the wall (as in this study), a separate clean B-mode acquisition gives a
more trustworthy diameter. This averages the color-masked wall-tracked diameter
over all frames of that clip and reports the dispersion so an operator can
reject a bad clip.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .config import ScanScaling
from .diameter import measure_diameter


@dataclass
class BModeDiameter:
    diameter_cm: float
    std_cm: float
    n_frames: int
    per_frame_cm: np.ndarray


def diameter_from_clip(frames_rgb: List[np.ndarray], s: ScanScaling,
                       reject_outliers: bool = True) -> BModeDiameter:
    """Robust diameter from a stack of clean B-mode frames."""
    vals = []
    for f in frames_rgb:
        try:
            vals.append(measure_diameter(f, s).diameter_cm)
        except Exception:
            continue
    arr = np.array([v for v in vals if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return BModeDiameter(float("nan"), float("nan"), 0, arr)

    if reject_outliers and arr.size >= 4:
        med = np.median(arr)
        keep = np.abs(arr - med) < 3 * (1.4826 * np.median(np.abs(arr - med)) + 1e-9)
        arr = arr[keep] if keep.any() else arr

    return BModeDiameter(
        diameter_cm=float(arr.mean()),
        std_cm=float(arr.std()),
        n_frames=int(arr.size),
        per_frame_cm=arr,
    )
