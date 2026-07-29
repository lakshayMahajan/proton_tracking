"""Locate the B-mode, spectral-Doppler and ECG panels in a Vevo composite PNG.

The Vevo export renders one image per frame: B-mode (+ color box) on top, the
PW spectral display in the middle, and the ECG/respiration trace along the
bottom, all on a black background with a grey calibration gutter on the right.

Panels are found from the horizontal/vertical projections of non-black pixels
rather than hard-coded coordinates, so the same code survives depth changes,
different sweep speeds and minor layout shifts between presets.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .config import Layout

Box = Tuple[int, int, int, int]


def _content_mask(gray: np.ndarray, black_thresh: int = 12) -> np.ndarray:
    return gray > black_thresh


def _bands(row_energy: np.ndarray, min_gap: int, min_height: int) -> List[Tuple[int, int]]:
    """Split a 1-D activity profile into contiguous active bands."""
    active = row_energy > 0
    bands, start = [], None
    gap = 0
    for i, a in enumerate(active):
        if a:
            if start is None:
                start = i
            gap = 0
        else:
            if start is not None:
                gap += 1
                if gap >= min_gap:
                    if i - gap - start >= min_height:
                        bands.append((start, i - gap))
                    start = None
    if start is not None and len(active) - start >= min_height:
        bands.append((start, len(active)))
    return bands


def detect_panels(gray: np.ndarray, layout: Layout | None = None) -> Layout:
    """Return a Layout with bmode/spectrum/ecg boxes filled in.

    Any box already pinned on `layout` is kept; only None boxes are detected.
    """
    layout = layout or Layout()
    H, W = gray.shape
    mask = _content_mask(gray)

    # Strip the right-hand calibration gutter (grey ticks/labels): find the
    # main image's right edge as the last column with strong vertical content.
    col_energy = mask.sum(axis=0)
    strong_cols = np.where(col_energy > 0.30 * H)[0]
    x_right = int(strong_cols.max()) if strong_cols.size else W - 1
    x_left = int(strong_cols.min()) if strong_cols.size else 0

    # Vertical bands of activity -> candidate panels.
    row_energy = mask[:, x_left:x_right].sum(axis=1)
    bands = _bands(row_energy, min_gap=max(4, H // 120), min_height=max(8, H // 60))

    # Assign the three tallest bands to panels by vertical order and priors.
    bands = sorted(bands, key=lambda b: (b[1] - b[0]), reverse=True)[:3]
    bands = sorted(bands, key=lambda b: b[0])   # top -> bottom

    names = ["bmode", "spectrum", "ecg"]
    for name, band in zip(names, bands):
        if getattr(layout, name) is None:
            y0, y1 = band
            setattr(layout, name, (x_left, y0, x_right, y1))

    # If fewer than three bands were found, split by band priors as a fallback.
    for name, (f0, f1) in zip(names, layout.band_priors):
        if getattr(layout, name) is None:
            setattr(layout, name, (x_left, int(f0 * H), x_right, int(f1 * H)))

    return layout


def crop(img: np.ndarray, box: Box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1]
