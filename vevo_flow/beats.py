"""Beat segmentation and per-beat feature extraction.

Two segmentation modes:

  * ECG-gated (preferred): partition the velocity trace at R-wave column
    positions from ecg.py. Each beat spans one R-R interval; systole/diastole
    boundaries are anchored to the cardiac cycle, not inferred from the
    velocity shape.
  * Velocity-peak (fallback): scipy.find_peaks on TAMean with a distance and
    prominence set from the signal MAD, for records without a usable ECG.

Per beat we log the FloWave.US feature set: peak systole, end diastole, nadir,
mean, and the systole/diastole durations.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Optional

import numpy as np

from .filters import mad, smooth


@dataclass
class Beat:
    index: int
    t_start_s: float
    duration_s: float
    mean_v_cm_s: float
    peak_systolic_cm_s: float
    end_diastolic_cm_s: float
    min_v_cm_s: float
    systole_s: float
    diastole_s: float
    heart_rate_bpm: float

    def as_dict(self):
        return asdict(self)


def segment_by_ecg(tamean: np.ndarray, r_peaks: np.ndarray, fs: float) -> List[Beat]:
    """One beat per R-R interval, features anchored to the R-wave."""
    beats: List[Beat] = []
    for i, (s, e) in enumerate(zip(r_peaks[:-1], r_peaks[1:])):
        seg = tamean[s:e]
        if seg.size < 3:
            continue
        beats.append(_beat_features(i, seg, s, fs))
    return beats


def segment_by_velocity(tamean: np.ndarray, fs: float,
                        max_hr_bpm: float = 700.0) -> List[Beat]:
    """Fallback: peak-pick the velocity trace when no ECG is available."""
    from scipy.signal import find_peaks

    s = smooth(tamean, 2)
    min_dist = max(1, int(round(fs * 60.0 / max_hr_bpm)))
    prom = max(1e-6, 1.0 * mad(s))
    peaks, _ = find_peaks(s, distance=min_dist, prominence=prom)

    beats: List[Beat] = []
    for i, (a, b) in enumerate(zip(peaks[:-1], peaks[1:])):
        seg = tamean[a:b]
        if seg.size < 3:
            continue
        beats.append(_beat_features(i, seg, a, fs))
    return beats


def _beat_features(index: int, seg: np.ndarray, start: int, fs: float) -> Beat:
    duration = len(seg) / fs
    peak_i = int(np.argmax(seg))
    # systole: onset of the beat to the systolic peak; diastole: remainder.
    systole = (peak_i + 1) / fs
    diastole = max(0.0, duration - systole)
    return Beat(
        index=index,
        t_start_s=start / fs,
        duration_s=duration,
        mean_v_cm_s=float(seg.mean()),
        peak_systolic_cm_s=float(seg.max()),
        end_diastolic_cm_s=float(seg[-1]),
        min_v_cm_s=float(seg.min()),
        systole_s=systole,
        diastole_s=diastole,
        heart_rate_bpm=(60.0 / duration) if duration > 0 else float("nan"),
    )


def segment(tamean: np.ndarray, fs: float,
            r_peaks: Optional[np.ndarray] = None) -> List[Beat]:
    """Segment beats, preferring ECG gating when R-peaks are supplied."""
    if r_peaks is not None and len(r_peaks) >= 2:
        return segment_by_ecg(tamean, r_peaks, fs)
    return segment_by_velocity(tamean, fs)
