"""VisualSonics Vevo raw-frame probe / decoder.

Vevo exports several undocumented binary layers per acquisition:

    .bimg   B-mode frame(s)          (~58 KB here)
    .dimg   spectral Doppler         (~1.87 MB here)
    .pimg   color/power Doppler       (~644 KB here)
    .overlay.bmp   rendered color overlay (standard BMP, readable directly)

The binary layouts are not published and differ across Vevo 770 / 2100 / 3100
and LAB versions, so this module does not assume a layout. It probes the file
for a header, infers plausible frame geometry from the byte count and the
dimensions declared in the paired .vxml, and returns typed frames only when the
geometry is self-consistent. Where it cannot decode, it reports what it found
so the format can be pinned down against a known frame.

Workflow to crack a new layer:
  1. probe(path)                      -> header guess + candidate geometries
  2. cross-check candidate (W,H) against .vxml ImageWidth/ImageHeight
  3. decode(path, geom)               -> (frames, H, W) once geometry is known
  4. sanity-check against the .overlay.bmp / .png render
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from math import gcd
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class RawProbe:
    path: str
    size_bytes: int
    header_ascii: str                 # printable head of the file, if any
    header_len_guess: int             # bytes before pixel data (heuristic)
    dtypes_tried: List[str]
    candidate_geometries: List["Geometry"] = field(default_factory=list)


@dataclass
class Geometry:
    width: int
    height: int
    dtype: str            # numpy dtype string, e.g. "uint8", "<u2", "<f4"
    n_frames: int
    header_bytes: int
    channels: int = 1

    @property
    def bytes_per_sample(self) -> int:
        return np.dtype(self.dtype).itemsize

    def total_pixel_bytes(self) -> int:
        return (self.width * self.height * self.channels
                * self.bytes_per_sample * self.n_frames)


# Candidate sample formats, most-likely first for each layer type.
_DTYPE_CANDIDATES = {
    "bimg": ["uint8", "<u2"],          # B-mode: 8- or 16-bit envelope
    "dimg": ["<u2", "<f4", "uint8"],   # Doppler power spectrum: often 16-bit
    "pimg": ["<u2", "uint8"],          # color/velocity map
}


def _printable_head(data: bytes, n: int = 256) -> str:
    head = data[:n]
    return "".join(chr(b) if 32 <= b < 127 else "." for b in head)


def _guess_header_len(data: bytes) -> int:
    """Heuristic: length of a leading ASCII/XML-ish header before binary data.

    Vevo layers frequently prefix pixel data with a short text or fixed-size
    struct header. Look for the first long run of non-printable bytes.
    """
    run_start = None
    for i, b in enumerate(data[:4096]):
        printable = 32 <= b < 127 or b in (9, 10, 13)
        if not printable:
            run_start = run_start if run_start is not None else i
        else:
            run_start = None
        if run_start is not None and i - run_start > 16:
            return run_start
    return 0


def _factor_geometries(pixel_bytes: int, dtype: str,
                       vxml_hint: Optional[Tuple[int, int]] = None,
                       max_candidates: int = 6) -> List[Tuple[int, int, int]]:
    """Enumerate (W, H, n_frames) whose byte product matches pixel_bytes.

    If a .vxml width/height hint is given, prefer geometries consistent with it.
    Returns (width, height, n_frames) tuples.
    """
    itemsize = np.dtype(dtype).itemsize
    if pixel_bytes % itemsize:
        return []
    samples = pixel_bytes // itemsize

    out: List[Tuple[int, int, int]] = []
    if vxml_hint:
        w, h = vxml_hint
        if w and h and samples % (w * h) == 0:
            out.append((w, h, samples // (w * h)))

    # Otherwise, propose near-square single frames and small frame counts.
    for n in (1, 2, 4, 8, 16, 85):
        if samples % n:
            continue
        per = samples // n
        w = int(round(per ** 0.5))
        # walk outward to find a factor pair close to square
        for dw in range(0, 64):
            for cand in (w + dw, w - dw):
                if cand > 1 and per % cand == 0:
                    out.append((cand, per // cand, n))
                    break
            else:
                continue
            break
        if len(out) >= max_candidates:
            break

    # de-dupe, keep order
    seen, uniq = set(), []
    for g in out:
        if g not in seen:
            seen.add(g)
            uniq.append(g)
    return uniq[:max_candidates]


def probe(path: str, vxml_hint: Optional[Tuple[int, int]] = None) -> RawProbe:
    """Inspect a raw layer and propose candidate geometries."""
    with open(path, "rb") as f:
        data = f.read()

    layer = _layer_kind(path)
    dtypes = _DTYPE_CANDIDATES.get(layer, ["uint8", "<u2", "<f4"])
    header_len = _guess_header_len(data)

    cands: List[Geometry] = []
    for dtype in dtypes:
        pixel_bytes = len(data) - header_len
        for (w, h, n) in _factor_geometries(pixel_bytes, dtype, vxml_hint):
            g = Geometry(width=w, height=h, dtype=dtype, n_frames=n,
                         header_bytes=header_len)
            if g.total_pixel_bytes() + header_len == len(data):
                cands.append(g)

    return RawProbe(
        path=path,
        size_bytes=len(data),
        header_ascii=_printable_head(data),
        header_len_guess=header_len,
        dtypes_tried=dtypes,
        candidate_geometries=cands,
    )


def decode(path: str, geom: Geometry) -> np.ndarray:
    """Decode a raw layer into (n_frames, H, W[, C]) given a known geometry."""
    with open(path, "rb") as f:
        f.seek(geom.header_bytes)
        raw = f.read()
    arr = np.frombuffer(raw, dtype=np.dtype(geom.dtype))
    expected = geom.width * geom.height * geom.channels * geom.n_frames
    if arr.size < expected:
        raise ValueError(f"{path}: {arr.size} samples < expected {expected}")
    arr = arr[:expected]
    shape = [geom.n_frames, geom.height, geom.width]
    if geom.channels > 1:
        shape.append(geom.channels)
    return arr.reshape(shape)


def read_overlay_bmp(path: str) -> np.ndarray:
    """The .overlay.bmp is a standard BMP; return it as (H, W, 3) uint8."""
    from .imageio import load_rgb
    return load_rgb(path)


def _layer_kind(path: str) -> str:
    p = path.lower()
    for ext in ("bimg", "dimg", "pimg"):
        if p.endswith("." + ext):
            return ext
    return "unknown"
