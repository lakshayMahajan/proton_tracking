"""Scaling and panel-geometry containers, plus sensible Vevo defaults.

Two kinds of calibration:

* ScanScaling  — physical units per pixel. Ideally read from the .vxml
                 (see vxml.py). Fall back to values derived from the axis
                 labels visible on the composite PNG.
* Layout       — bounding boxes (in PNG pixels) of the B-mode, spectrum and
                 ECG panels. Auto-detected by panels.py, but can be pinned
                 here when auto-detection is unreliable for a given preset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class ScanScaling:
    """Physical scaling for one acquisition.

    All *_per_px are POSITIVE magnitudes; sign handling lives in the extractor
    (rows above the baseline are positive/antegrade velocity).
    """

    # Spectral Doppler (middle panel)
    cm_s_per_px: float           # velocity axis: cm/s per pixel row
    s_per_px: float              # time axis: seconds per pixel column
    baseline_row: Optional[int] = None   # zero-velocity row inside spectrum panel
    v_min_cm_s: Optional[float] = None   # axis bottom label (e.g. -34.7 cm/s)
    v_max_cm_s: Optional[float] = None   # axis top label   (e.g. 138.9 cm/s)

    # B-mode (top panel)
    cm_per_px: Optional[float] = None    # depth/lateral scale, cm per pixel

    # Doppler geometry
    angle_deg: float = 0.0               # steering/insonation angle (already
                                         # applied by scanner if nonzero here)

    # Provenance
    source: str = "unknown"              # "vxml" | "axis-labels" | "manual"

    @property
    def angle_correction(self) -> float:
        """1/cos(theta). 1.0 when the scanner already corrected (angle_deg=0)."""
        import math
        if not self.angle_deg:
            return 1.0
        c = math.cos(math.radians(self.angle_deg))
        if abs(c) < 1e-6:
            raise ValueError("angle >= 90 deg: velocity undefined")
        return 1.0 / c


@dataclass
class Layout:
    """Panel bounding boxes as (x0, y0, x1, y1) in PNG pixel coords.

    None means "auto-detect this panel" (panels.detect_panels).
    """

    bmode: Optional[Tuple[int, int, int, int]] = None
    spectrum: Optional[Tuple[int, int, int, int]] = None
    ecg: Optional[Tuple[int, int, int, int]] = None

    # Fraction of the frame height each panel occupies, used only as a prior
    # to disambiguate auto-detected content bands. Vevo composite (top->bottom):
    # B-mode ~ 0.00-0.45, spectrum ~ 0.45-0.80, ECG ~ 0.80-0.90.
    band_priors: Tuple[Tuple[float, float], ...] = field(
        default_factory=lambda: ((0.00, 0.46), (0.46, 0.80), (0.80, 0.92))
    )


# Fallback scaling read off the composite PNG axis labels seen in this study:
#   velocity axis: -347 .. 1389 mm/s   (= -34.7 .. 138.9 cm/s)
#   time axis:     0.0 .. ~0.78 s
# These are only used if no .vxml is available; vxml values always win.
STUDY_PNG_FALLBACK = dict(
    v_min_cm_s=-34.7,
    v_max_cm_s=138.9,
    sweep_seconds=0.78,
)
