"""Volumetric flow and shear rate.

    area   = pi * (d/2)^2                         [cm^2]
    Q(t)   = TAMean(t) * area(t) * 60             [mL/min]   (cm/s * cm^2 * 60)
    shear  = 4 * TAMean(t) / d(t)                 [1/s]

Diameter and velocity are sampled on different clocks (B-mode vs Doppler frame
rate), so diameter is interpolated onto the velocity/beat timestamps before the
per-beat product. Matches the FloWave.US formulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .beats import Beat


@dataclass
class BeatFlow:
    beat: Beat
    diameter_cm: float
    area_cm2: float
    flow_ml_min: float
    shear_rate_s: float


def _area(d_cm: float) -> float:
    return float(np.pi * (d_cm / 2.0) ** 2)


def interp_diameter(beat_times_s: np.ndarray,
                    diam_times_s: np.ndarray,
                    diam_cm: np.ndarray) -> np.ndarray:
    """Linear-interpolate a diameter series onto beat timestamps."""
    if len(diam_times_s) == 1:
        return np.full_like(beat_times_s, diam_cm[0], dtype=float)
    return np.interp(beat_times_s, diam_times_s, diam_cm)


def per_beat_flow(beats: List[Beat],
                  diam_times_s: np.ndarray,
                  diam_cm: np.ndarray) -> List[BeatFlow]:
    """Combine per-beat mean velocity with interpolated diameter -> flow."""
    if not beats:
        return []
    bt = np.array([b.t_start_s + 0.5 * b.duration_s for b in beats])
    d = interp_diameter(bt, np.asarray(diam_times_s), np.asarray(diam_cm))

    out: List[BeatFlow] = []
    for beat, d_cm in zip(beats, d):
        area = _area(d_cm)
        q = beat.mean_v_cm_s * area * 60.0
        shear = (4.0 * beat.mean_v_cm_s / d_cm) if d_cm > 0 else float("nan")
        out.append(BeatFlow(beat=beat, diameter_cm=float(d_cm),
                            area_cm2=area, flow_ml_min=q, shear_rate_s=shear))
    return out


def mean_flow(beat_flows: List[BeatFlow], span: int = 3) -> np.ndarray:
    """Moving average of beat flow over `span` beats (mL/min)."""
    q = np.array([bf.flow_ml_min for bf in beat_flows], dtype=float)
    if q.size == 0:
        return q
    k = np.ones(min(span, q.size)) / min(span, q.size)
    return np.convolve(q, k, mode="same")


def weighted_mean_flow(beat_flows: List[BeatFlow]) -> float:
    """Systole/diastole duration-weighted mean flow across all beats."""
    if not beat_flows:
        return float("nan")
    num = sum(bf.flow_ml_min * bf.beat.duration_s for bf in beat_flows)
    den = sum(bf.beat.duration_s for bf in beat_flows)
    return num / den if den else float("nan")
