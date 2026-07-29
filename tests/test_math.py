"""Unit tests for the deterministic numeric core.

These exercise the math (filters, DP wall tracking, flow formulae, stitching
overlap) on constructed arrays — no ultrasound data required. They pin the
formulae against the FloWave.US definitions.
"""

import numpy as np
import pytest

from vevo_flow.filters import savgol, mad, moving_average
from vevo_flow.flow import _area, per_beat_flow, weighted_mean_flow, interp_diameter
from vevo_flow.beats import Beat
from vevo_flow.diameter import _dp_track, _subpixel
from vevo_flow.stitch import new_columns


def test_savgol_preserves_cubic():
    # A 3rd-order SG filter reproduces a cubic exactly (interior points).
    x = np.linspace(-3, 3, 51)
    y = 2 * x**3 - x**2 + 0.5 * x + 4
    sm = savgol(y, window=11, order=3)
    assert np.allclose(sm[5:-5], y[5:-5], atol=1e-6)


def test_mad_matches_std_for_normal_scale():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 2.0, 20000)
    assert abs(mad(x) - 2.0) < 0.1


def test_moving_average_flat():
    x = np.ones(10)
    assert np.allclose(moving_average(x, 3), 1.0)


def test_area_formula():
    # area = pi (d/2)^2 ; d=0.4 cm -> 0.12566 cm^2
    assert _area(0.4) == pytest.approx(np.pi * 0.04, rel=1e-9)


def test_flow_formula_units():
    # Q = mean_v[cm/s] * area[cm^2] * 60 -> mL/min
    beat = Beat(index=0, t_start_s=0.0, duration_s=0.15, mean_v_cm_s=10.0,
                peak_systolic_cm_s=40.0, end_diastolic_cm_s=5.0, min_v_cm_s=2.0,
                systole_s=0.05, diastole_s=0.10, heart_rate_bpm=400.0)
    bf = per_beat_flow([beat], np.array([0.075]), np.array([0.04]))[0]
    expected = 10.0 * (np.pi * 0.02**2) * 60.0
    assert bf.flow_ml_min == pytest.approx(expected, rel=1e-9)
    # shear = 4 v / d
    assert bf.shear_rate_s == pytest.approx(4 * 10.0 / 0.04, rel=1e-9)


def test_weighted_mean_flow_duration_weighting():
    beats = [
        Beat(0, 0.0, 0.10, 10, 40, 5, 2, 0.04, 0.06, 600),
        Beat(1, 0.10, 0.20, 20, 50, 8, 3, 0.05, 0.15, 300),
    ]
    bfs = per_beat_flow(beats, np.array([0.05, 0.20]), np.array([0.04, 0.04]))
    wm = weighted_mean_flow(bfs)
    # duration-weighted mean of the two flows
    num = bfs[0].flow_ml_min * 0.10 + bfs[1].flow_ml_min * 0.20
    assert wm == pytest.approx(num / 0.30, rel=1e-9)


def test_interp_diameter_single_value():
    d = interp_diameter(np.array([0.1, 0.2, 0.3]), np.array([0.15]), np.array([0.05]))
    assert np.allclose(d, 0.05)


def test_dp_track_follows_ridge():
    # A diagonal bright ridge; DP should follow it row by row.
    H, W = 20, 30
    score = np.zeros((H, W))
    ridge = (np.linspace(3, 16, W)).astype(int)
    for x, r in enumerate(ridge):
        score[r, x] = 10.0
    path = _dp_track(score, jump_penalty=0.5, max_jump=2)
    assert np.mean(np.abs(path - ridge)) < 1.0


def test_subpixel_centres_parabola():
    H, W = 7, 3
    score = np.zeros((H, W))
    # symmetric peak at row 3 -> subpixel should stay ~3.0
    for x in range(W):
        score[:, x] = [0, 1, 2, 3, 2, 1, 0]
    rows = np.array([3, 3, 3])
    refined = _subpixel(score, rows)
    assert np.allclose(refined, 3.0, atol=1e-6)


def test_stitch_overlap_detects_new_columns():
    rng = np.random.default_rng(1)
    full = rng.random((10, 60))
    prev = full[:, :50]
    incoming = full[:, 20:]        # 40 wide, 30 overlap with prev tail, 10 new
    k = new_columns(prev[:, -40:], incoming)
    assert 8 <= k <= 12
