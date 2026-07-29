"""ECG strip extraction and R-wave detection.

The Vevo composite carries a physiological ECG (and respiration) trace along
the bottom. This is the key advantage over screen-capture AVI: cardiac cycles
can be gated on the R-wave instead of peak-picking the velocity waveform with
an operator-tuned threshold.

Approach: trace the green ECG line's vertical position per column to recover a
1-D signal, then detect R-peaks with a Pan-Tompkins-style derivative + squaring
+ moving-integration pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .filters import moving_average, smooth


@dataclass
class EcgTrace:
    signal: np.ndarray        # (W,) ECG amplitude vs column (up = positive)
    r_peaks: np.ndarray       # column indices of R-waves
    fs_px: float              # samples (columns) per second, from time scaling


def extract_ecg_signal(rgb_strip: np.ndarray) -> np.ndarray:
    """Recover a 1-D ECG signal from the colored trace strip.

    The trace is green on black. For each column take the intensity-weighted
    centroid of the green channel; invert so screen-up is positive amplitude.
    """
    x = rgb_strip.astype(np.float32)
    green = x[..., 1] - 0.5 * (x[..., 0] + x[..., 2])   # green-dominant response
    green = np.clip(green, 0, None)

    H, W = green.shape
    rows = np.arange(H)[:, None]
    weight = green.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        centroid = np.where(weight > 0,
                            (green * rows).sum(axis=0) / np.maximum(weight, 1e-9),
                            np.nan)
    # fill gaps, invert (row 0 is top of screen)
    centroid = _fill_nan(centroid)
    sig = (H - centroid)
    sig -= np.nanmedian(sig)
    return sig


def detect_r_peaks(sig: np.ndarray, fs_px: float,
                   min_hr_bpm: float = 250.0, max_hr_bpm: float = 700.0) -> np.ndarray:
    """Pan-Tompkins-style R-peak detection tuned for mouse heart rates.

    Mouse HR is ~300-650 bpm, so the refractory window is much shorter than the
    human default. fs_px is columns per second (from time scaling).
    """
    s = smooth(sig, 3)
    deriv = np.gradient(s)
    sq = deriv ** 2
    win = max(1, int(round(fs_px * 0.01)))          # ~10 ms integration window
    integrated = moving_average(sq, win)

    thresh = integrated.mean() + 0.5 * integrated.std()
    min_dist = max(1, int(round(fs_px * 60.0 / max_hr_bpm)))

    peaks = _local_maxima(integrated, thresh, min_dist)
    # snap each detection to the nearest true amplitude peak in the raw signal
    return _snap_to_peak(s, peaks, radius=min_dist // 2 or 1)


def extract_ecg(rgb_strip: np.ndarray, fs_px: float) -> EcgTrace:
    sig = extract_ecg_signal(rgb_strip)
    peaks = detect_r_peaks(sig, fs_px)
    return EcgTrace(signal=sig, r_peaks=peaks, fs_px=fs_px)


# --- helpers ---------------------------------------------------------------

def _fill_nan(a: np.ndarray) -> np.ndarray:
    a = a.copy()
    idx = np.arange(len(a))
    good = ~np.isnan(a)
    if good.sum() < 2:
        return np.nan_to_num(a)
    a[~good] = np.interp(idx[~good], idx[good], a[good])
    return a


def _local_maxima(x: np.ndarray, thresh: float, min_dist: int) -> np.ndarray:
    cand = np.where(x > thresh)[0]
    peaks = []
    last = -min_dist
    for i in cand:
        if i - last < min_dist:
            if peaks and x[i] > x[peaks[-1]]:
                peaks[-1] = i
                last = i
            continue
        peaks.append(i)
        last = i
    return np.asarray(peaks, dtype=int)


def _snap_to_peak(sig: np.ndarray, peaks: np.ndarray, radius: int) -> np.ndarray:
    out = []
    for p in peaks:
        lo, hi = max(0, p - radius), min(len(sig), p + radius + 1)
        out.append(lo + int(np.argmax(sig[lo:hi])))
    return np.asarray(sorted(set(out)), dtype=int)
