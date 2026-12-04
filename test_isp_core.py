"""I test three core functions from my EE 513 Project 2 independently.

I use small, known arrays so I can verify the expected behavior
without opening Jupyter or loading any of my RAW captures or models.
Run: python -m pytest -v test_isp_core.py
"""

import numpy as np

from isp_core import mhc_bggr, normalized_mosaic, pack_bggr, unpack_bggr


def test_bggr_pack_unpack_round_trip():
    """I check that packing and unpacking recover my original Bayer values."""
    mosaic = np.arange(8 * 10, dtype=np.uint16).reshape(8, 10)
    packed = pack_bggr(mosaic)
    assert packed.shape == (4, 5, 4)
    np.testing.assert_array_equal(packed[..., 0], mosaic[0::2, 0::2])
    np.testing.assert_array_equal(packed[..., 3], mosaic[1::2, 1::2])
    np.testing.assert_array_equal(unpack_bggr(packed), mosaic)
    assert unpack_bggr(packed).dtype == mosaic.dtype


def test_normalized_mosaic_black_white_and_clipping():
    """I check black level, saturation, midpoint, and clipping behavior."""
    samples = np.array([0, 527, 528, 2055, 3582, 4095], dtype=np.uint16)
    expected = np.array([0, 0, 0, 0.5, 1, 1], dtype=np.float32)
    np.testing.assert_allclose(normalized_mosaic(samples), expected, rtol=0, atol=1e-7)
    assert normalized_mosaic(samples).dtype == np.float32


def test_mhc_preserves_measured_bggr_sensor_samples():
    """I verify that MHC does not change actual Bayer sensor samples."""
    rng = np.random.default_rng(513)
    mosaic = rng.random((12, 14), dtype=np.float32)
    rgb = mhc_bggr(mosaic)
    assert rgb.shape == (12, 14, 3)
    np.testing.assert_array_equal(rgb[0::2, 0::2, 2], mosaic[0::2, 0::2])  # I check blue samples
    np.testing.assert_array_equal(rgb[0::2, 1::2, 1], mosaic[0::2, 1::2])  # I check green samples
    np.testing.assert_array_equal(rgb[1::2, 0::2, 1], mosaic[1::2, 0::2])  # I check green samples
    np.testing.assert_array_equal(rgb[1::2, 1::2, 0], mosaic[1::2, 1::2])  # I check red samples
    assert np.isfinite(rgb).all()
