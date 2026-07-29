"""Small 1-D signal helpers (no SciPy dependency for these).

Savitzky-Golay is implemented directly so the diameter smoothing matches the
FloWave.US setting (3rd order, 11-point window) without pulling in SciPy just
for one call. SciPy is still used elsewhere for peak finding where its
prominence handling is worth the dependency.
"""

from __future__ import annotations

import numpy as np


def moving_average(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1:
        return x.astype(float)
    k = np.ones(win) / win
    return np.convolve(x, k, mode="same")


def smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing via a small separable kernel."""
    if sigma <= 0:
        return x.astype(float)
    radius = max(1, int(round(3 * sigma)))
    t = np.arange(-radius, radius + 1)
    k = np.exp(-(t ** 2) / (2 * sigma ** 2))
    k /= k.sum()
    return np.convolve(x, k, mode="same")


def savgol(x: np.ndarray, window: int = 11, order: int = 3) -> np.ndarray:
    """Savitzky-Golay smoothing (least-squares polynomial), FloWave defaults.

    Edges are handled by reflection so the output length matches the input.
    """
    x = np.asarray(x, dtype=float)
    if window % 2 == 0:
        window += 1
    if window <= order:
        return x
    half = window // 2

    # Design matrix for a local polynomial fit; row 0 of the pseudoinverse are
    # the smoothing coefficients (value at the window centre).
    j = np.arange(-half, half + 1)
    A = np.vander(j, order + 1, increasing=True)
    coeffs = np.linalg.pinv(A)[0]

    padded = np.pad(x, half, mode="reflect")
    return np.convolve(padded, coeffs[::-1], mode="valid")


def mad(x: np.ndarray) -> float:
    """Median absolute deviation, scaled to be a std estimator."""
    med = np.median(x)
    return 1.4826 * np.median(np.abs(x - med))
