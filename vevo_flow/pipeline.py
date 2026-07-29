"""End-to-end analysis of one Vevo acquisition (composite-PNG path).

Given a rendered composite PNG (+ optional .vxml), run the full chain:

    scaling (vxml or axis-labels)
      -> panel detection
      -> spectral trace (TAMean / TAMAX)
      -> ECG R-wave gating
      -> beat segmentation + features
      -> diameter (color-masked wall tracking)
      -> per-beat flow + shear rate

A study is a directory of acquisition folders; analyze_study() walks it and
concatenates the per-acquisition beat tables.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from . import vxml as vxml_mod
from .beats import Beat, segment
from .config import Layout, ScanScaling, STUDY_PNG_FALLBACK
from .diameter import DiameterResult, measure_diameter
from .ecg import EcgTrace, extract_ecg
from .flow import BeatFlow, mean_flow, per_beat_flow, weighted_mean_flow
from .imageio import gray_no_color, load_rgb, to_gray
from .panels import crop, detect_panels
from .spectrum import SpectrumTrace, extract_trace


@dataclass
class AcquisitionResult:
    name: str
    png_path: str
    scaling: ScanScaling
    layout: Layout
    trace: SpectrumTrace
    ecg: Optional[EcgTrace]
    diameter: Optional[DiameterResult]
    beats: List[Beat]
    beat_flows: List[BeatFlow]
    fs: float                        # velocity samples per second (columns/s)
    weighted_mean_flow_ml_min: float = field(default=float("nan"))

    def to_rows(self) -> List[dict]:
        """Flatten to per-beat dict rows for CSV/pandas export."""
        rows = []
        for bf in self.beat_flows:
            row = {"acquisition": self.name}
            row.update(bf.beat.as_dict())
            row.update(dict(diameter_cm=bf.diameter_cm,
                            area_cm2=bf.area_cm2,
                            flow_ml_min=bf.flow_ml_min,
                            shear_rate_s=bf.shear_rate_s))
            rows.append(row)
        return rows


def _resolve_scaling(png_path: str, vxml_path: Optional[str],
                     spectrum_height: int) -> ScanScaling:
    """Prefer .vxml scaling; fall back to composite-PNG axis labels."""
    if vxml_path and os.path.exists(vxml_path):
        s = vxml_mod.parse_scaling(vxml_path)
        if vxml_mod.scaling_is_complete(s):
            return s

    # Fallback: derive cm/s per pixel from the axis span over the panel height.
    fb = STUDY_PNG_FALLBACK
    vspan = fb["v_max_cm_s"] - fb["v_min_cm_s"]
    cm_s_per_px = vspan / max(1, spectrum_height)
    return ScanScaling(
        cm_s_per_px=cm_s_per_px,
        s_per_px=0.0,            # set later from sweep duration / panel width
        v_min_cm_s=fb["v_min_cm_s"],
        v_max_cm_s=fb["v_max_cm_s"],
        source="axis-labels",
    )


def analyze_acquisition(png_path: str,
                        vxml_path: Optional[str] = None,
                        layout: Optional[Layout] = None,
                        sweep_seconds: Optional[float] = None) -> AcquisitionResult:
    """Analyze one composite-PNG frame."""
    rgb = load_rgb(png_path)
    gray = to_gray(rgb)
    layout = detect_panels(gray, layout)

    spec_rgb = crop(rgb, layout.spectrum)
    spec_gray = gray_no_color(spec_rgb, fill="zero")
    ecg_rgb = crop(rgb, layout.ecg)

    scaling = _resolve_scaling(png_path, vxml_path, spec_gray.shape[0])

    # Time scaling: columns/second. From .vxml s_per_px when present, else from
    # the sweep duration spanning the spectrum panel width.
    width = spec_gray.shape[1]
    if scaling.s_per_px:
        fs = 1.0 / scaling.s_per_px
    else:
        sweep = sweep_seconds or STUDY_PNG_FALLBACK["sweep_seconds"]
        scaling.s_per_px = sweep / max(1, width)
        fs = width / sweep

    trace = extract_trace(spec_gray, scaling)

    # ECG gating (velocity trace and ECG share the horizontal time axis, so
    # R-peak columns index directly into the trace).
    ecg = None
    r_peaks = None
    try:
        ecg = extract_ecg(ecg_rgb, fs_px=fs)
        r_peaks = ecg.r_peaks
    except Exception:
        ecg = None

    beats = segment(trace.tamean_cm_s, fs, r_peaks=r_peaks)

    # Diameter (single value per frame from the B-mode panel). Requires cm/px.
    diam_res = None
    if scaling.cm_per_px:
        try:
            diam_res = measure_diameter(crop(rgb, layout.bmode), scaling)
        except Exception:
            diam_res = None

    beat_flows: List[BeatFlow] = []
    if diam_res and not np.isnan(diam_res.diameter_cm):
        bt = np.array([b.t_start_s + 0.5 * b.duration_s for b in beats])
        d_series = np.full(max(1, len(bt)), diam_res.diameter_cm)
        beat_flows = per_beat_flow(beats, bt if len(bt) else np.array([0.0]), d_series)

    result = AcquisitionResult(
        name=os.path.splitext(os.path.basename(png_path))[0],
        png_path=png_path,
        scaling=scaling,
        layout=layout,
        trace=trace,
        ecg=ecg,
        diameter=diam_res,
        beats=beats,
        beat_flows=beat_flows,
        fs=fs,
        weighted_mean_flow_ml_min=weighted_mean_flow(beat_flows),
    )
    return result


def _find_vxml_for(png_path: str) -> Optional[str]:
    cand = os.path.splitext(png_path)[0] + ".vxml"
    return cand if os.path.exists(cand) else None


def analyze_study(study_dir: str) -> List[AcquisitionResult]:
    """Analyze every acquisition PNG under a study directory tree."""
    pngs = sorted(glob.glob(os.path.join(study_dir, "**", "*.png"), recursive=True))
    results = []
    for png in pngs:
        try:
            results.append(analyze_acquisition(png, vxml_path=_find_vxml_for(png)))
        except Exception as exc:  # keep going; log the failure per file
            print(f"[skip] {png}: {exc}")
    return results
