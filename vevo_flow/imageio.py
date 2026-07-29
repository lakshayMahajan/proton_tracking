"""Image loading and color-Doppler separation.

The composite PNG mixes a grayscale B-mode/spectrum with a colored flow
overlay. Several stages need the grayscale intensity with the color removed
(spectrum moments, wall gradients), so color handling lives here in one place.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from PIL import Image


def load_rgb(path: str) -> np.ndarray:
    """Load an image as an (H, W, 3) uint8 RGB array."""
    im = Image.open(path).convert("RGB")
    return np.asarray(im)


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """Rec. 601 luma, uint8."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y.astype(np.uint8)


def color_saturation(rgb: np.ndarray) -> np.ndarray:
    """HSV-style saturation in [0,1]; grayscale pixels -> ~0."""
    x = rgb.astype(np.float32)
    mx = x.max(axis=-1)
    mn = x.min(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sat = np.where(mx > 0, (mx - mn) / mx, 0.0)
    return sat


def color_doppler_mask(rgb: np.ndarray, sat_thresh: float = 0.25) -> np.ndarray:
    """Boolean mask of colored (flow overlay / caliper) pixels.

    Grayscale ultrasound has R~=G~=B (low saturation). Color Doppler reds/blues
    and yellow/green calipers are highly saturated. Used to exclude painted
    pixels before wall detection and before spectral moments.
    """
    return color_saturation(rgb) > sat_thresh


def gray_no_color(rgb: np.ndarray, fill: str = "interp") -> np.ndarray:
    """Grayscale image with colored pixels removed.

    fill='zero'   -> colored pixels set to 0
    fill='interp' -> colored pixels filled by vertical nearest-neighbour so a
                     wall-gradient search doesn't see a hard color edge.
    """
    gray = to_gray(rgb).astype(np.float32)
    colored = color_doppler_mask(rgb)
    if fill == "zero":
        gray[colored] = 0.0
        return gray.astype(np.uint8)

    out = gray.copy()
    for x in range(out.shape[1]):
        col = out[:, x]
        bad = colored[:, x]
        if bad.all() or not bad.any():
            continue
        good_idx = np.where(~bad)[0]
        col[bad] = np.interp(np.where(bad)[0], good_idx, col[good_idx])
    return out.astype(np.uint8)
