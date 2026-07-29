"""Parse Vevo .vxml sidecars for pixel scaling.

Vevo writes an XML parameter file per acquisition (<name>.vxml, ~800 KB) plus
Study.vxml / MeasurementInfo.vxml at study level. The schema is not public and
varies by software version, so this parser is defensive: it walks the whole
tree and matches parameter names by keyword rather than assuming fixed paths.

Fills a ScanScaling from whatever it can find; missing fields stay None so the
caller can fall back to axis-label calibration.
"""

from __future__ import annotations

import re
from typing import Dict, Optional

# Prefer defusedxml (blocks XXE / billion-laughs). Fall back to stdlib for
# environments without it — Vevo sidecars are local and trusted, but parsing
# untrusted XML with the stdlib default is a known hazard.
try:  # pragma: no cover - trivial import guard
    from defusedxml import ElementTree as ET
    _DEFUSED = True
except ImportError:  # pragma: no cover
    import xml.etree.ElementTree as ET
    _DEFUSED = False

from .config import ScanScaling


def _localname(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _flatten(path: str):
    return ET.parse(path).getroot()


def _collect_params(root) -> Dict[str, str]:
    """Best-effort {name: value} map from a Vevo parameter tree.

    Handles the two shapes seen in Vevo exports:
      <parameter name="X" value="Y"/>            (attribute form)
      <X>Y</X>                                    (element form)
    Keys are lowercased local names; later duplicates win.
    """
    out: Dict[str, str] = {}
    for el in root.iter():
        name = None
        val = None
        # attribute form
        attrs = {k.lower(): v for k, v in el.attrib.items()}
        for k in ("name", "id", "key"):
            if k in attrs:
                name = attrs[k]
                break
        for k in ("value", "val", "data"):
            if k in attrs:
                val = attrs[k]
                break
        if name is not None and val is not None:
            out[name.strip().lower()] = val.strip()
        # element form
        text = (el.text or "").strip()
        if text and not list(el):
            out.setdefault(_localname(el.tag).strip().lower(), text)
    return out


def _find_num(params: Dict[str, str], *keywords: str) -> Optional[float]:
    """First numeric value whose key contains ALL keywords (case-insensitive)."""
    for key, raw in params.items():
        if all(kw in key for kw in keywords):
            m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", raw)
            if m:
                try:
                    return float(m.group())
                except ValueError:
                    continue
    return None


def parse_scaling(vxml_path: str) -> ScanScaling:
    """Build a ScanScaling from a .vxml. Unknown fields left as None."""
    root = _flatten(vxml_path)
    p = _collect_params(root)

    # --- velocity axis: cm/s per pixel -------------------------------------
    # Common Vevo keys: "PW/Velocity Range", "Pixel/cm", "Doppler Scale".
    # Prefer an explicit per-pixel value; else derive from range / height.
    cm_s_per_px = _find_num(p, "velocity", "per", "pixel")
    if cm_s_per_px is None:
        cm_s_per_px = _find_num(p, "doppler", "scale")

    v_min = _find_num(p, "velocity", "min")
    v_max = _find_num(p, "velocity", "max")
    # Vevo often stores mm/s; normalise to cm/s if the magnitude looks like mm/s.
    v_min, v_max = _normalise_velocity(v_min, v_max)

    # --- time axis: seconds per pixel --------------------------------------
    s_per_px = _find_num(p, "time", "per", "pixel")
    if s_per_px is None:
        sweep = _find_num(p, "sweep", "speed")   # mm/s on screen — not usable alone
        # leave None; pipeline derives from frame timing when absent

    # --- B-mode depth scale: cm per pixel ----------------------------------
    cm_per_px = _find_num(p, "depth", "per", "pixel")
    if cm_per_px is None:
        cm_per_px = _find_num(p, "pixel", "cm")   # may be px/cm -> invert
        if cm_per_px and cm_per_px > 1.0:
            cm_per_px = 1.0 / cm_per_px

    # --- angle -------------------------------------------------------------
    angle = _find_num(p, "steering", "angle")
    if angle is None:
        angle = _find_num(p, "doppler", "angle")

    baseline = _find_num(p, "baseline")
    baseline = int(baseline) if baseline is not None else None

    return ScanScaling(
        cm_s_per_px=cm_s_per_px if cm_s_per_px else 0.0,
        s_per_px=s_per_px if s_per_px else 0.0,
        baseline_row=baseline,
        v_min_cm_s=v_min,
        v_max_cm_s=v_max,
        cm_per_px=cm_per_px,
        angle_deg=angle if angle is not None else 0.0,
        source="vxml",
    )


def _normalise_velocity(vmin: Optional[float], vmax: Optional[float]):
    """Convert mm/s -> cm/s when values look like mm/s (|v| > ~500)."""
    def conv(v):
        if v is None:
            return None
        return v / 10.0 if abs(v) > 500 else v
    return conv(vmin), conv(vmax)


def scaling_is_complete(s: ScanScaling) -> bool:
    """True when the .vxml gave us enough to skip axis-label calibration."""
    return bool(s.cm_s_per_px) and bool(s.s_per_px)
