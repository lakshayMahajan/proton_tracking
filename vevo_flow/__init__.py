"""
vevo_flow — blood velocity / diameter / flow from VisualSonics Vevo exports.

Reimplements the FloWave.US pipeline (Coolbaugh et al., J Appl Physiol 2016)
adapted to Vevo raw exports instead of screen-capture AVI:

  1. import        -> load composite PNG (and/or raw .bimg/.dimg/.pimg + .vxml)
  2. scaling       -> read pixel scaling from .vxml (no OCR needed)
  3. velocity      -> intensity-weighted TAMean + TAMAX envelope per column
  4. ecg gating    -> R-wave detection from the ECG strip (Vevo advantage)
  5. diameter      -> B-mode wall tracking with color-Doppler masking
  6. beats + flow  -> per-beat features, Q = TAMean * pi*(d/2)^2 * 60 [mL/min]

The velocity/ECG/beat/flow path runs on the rendered composite PNG, whose
layout is confirmed. The raw-format decode (raw.py) is a probe: Vevo binaries
are undocumented, so it discovers structure rather than assuming it.
"""

__version__ = "0.1.0"

from .config import Layout, ScanScaling
from .pipeline import analyze_acquisition, AcquisitionResult

__all__ = [
    "Layout",
    "ScanScaling",
    "analyze_acquisition",
    "AcquisitionResult",
    "__version__",
]
