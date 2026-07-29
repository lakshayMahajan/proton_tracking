"""Tests for the raw-layer geometry solver.

Byte-count factoring is deterministic, so we can verify the geometry search
finds a known (W, H, frames) without any real Vevo file.
"""

import numpy as np

from vevo_flow.raw import _factor_geometries, Geometry


def test_factor_matches_vxml_hint():
    # 256x192 single frame, uint8 -> 49152 bytes; hint should win first.
    pixel_bytes = 256 * 192
    geoms = _factor_geometries(pixel_bytes, "uint8", vxml_hint=(256, 192))
    assert geoms[0] == (256, 192, 1)


def test_factor_16bit_frame_count():
    # 200x150, 16-bit, 4 frames -> total samples 120000
    pixel_bytes = 200 * 150 * 2 * 4
    geoms = _factor_geometries(pixel_bytes, "<u2", vxml_hint=(200, 150))
    assert (200, 150, 4) in geoms


def test_geometry_byte_accounting():
    g = Geometry(width=200, height=150, dtype="<u2", n_frames=4, header_bytes=64)
    assert g.bytes_per_sample == 2
    assert g.total_pixel_bytes() == 200 * 150 * 2 * 4


def test_factor_rejects_misaligned():
    # An odd byte count can't be 16-bit samples.
    geoms = _factor_geometries(49153, "<u2")
    assert geoms == []
