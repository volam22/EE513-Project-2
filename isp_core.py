"""I keep the core RAW/BGGR functions from my EE 513 Project 2 in one module.

My camera uses a BGGR Bayer pattern: B at even/even, G at even/odd
and odd/even, and R at odd/odd pixel positions.
I use these same functions in my reproduction script and standalone tests.
"""

import numpy as np
from scipy.ndimage import convolve

BLACK = 528.0
WHITE = 3582.0
SPAN = WHITE - BLACK

# I reuse my original MHC demosaicing kernels without changing their values.
K_G = np.array([
    [0, 0, -1, 0, 0], [0, 0, 2, 0, 0],
    [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0],
    [0, 0, -1, 0, 0]
], dtype=np.float32) / 8.0
K_H = np.array([
    [0, 0, 0.5, 0, 0], [0, -1, 0, -1, 0],
    [-1, 4, 5, 4, -1], [0, -1, 0, -1, 0],
    [0, 0, 0.5, 0, 0]
], dtype=np.float32) / 8.0
K_V = K_H.T.copy()
K_D = np.array([
    [0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0],
    [-1.5, 0, 6, 0, -1.5], [0, 2, 0, 2, 0],
    [0, 0, -1.5, 0, 0]
], dtype=np.float32) / 8.0


def pack_bggr(mosaic):
    """I separate my BGGR mosaic into four sensor-color planes."""
    assert mosaic.ndim == 2 and all(n % 2 == 0 for n in mosaic.shape)
    return np.stack([
        mosaic[0::2, 0::2], mosaic[0::2, 1::2],
        mosaic[1::2, 0::2], mosaic[1::2, 1::2]
    ], axis=-1)


def unpack_bggr(packed):
    """I rebuild the Bayer mosaic from the four packed planes."""
    h, w, channels = packed.shape
    assert channels == 4
    mosaic = np.empty((2 * h, 2 * w), dtype=packed.dtype)
    mosaic[0::2, 0::2] = packed[..., 0]
    mosaic[0::2, 1::2] = packed[..., 1]
    mosaic[1::2, 0::2] = packed[..., 2]
    mosaic[1::2, 1::2] = packed[..., 3]
    return mosaic


def normalized_mosaic(raw_dn):
    """I subtract my measured black level, normalize, and clip to [0, 1]."""
    return np.clip((raw_dn.astype(np.float32) - BLACK) / SPAN, 0.0, 1.0)


def mhc_bggr(mosaic):
    """I fill in missing RGB values while keeping measured BGGR sites."""
    h, w = mosaic.shape
    rgb = np.empty((h, w, 3), dtype=np.float32)
    rgb[1::2, 1::2, 0] = mosaic[1::2, 1::2]
    rgb[0::2, 1::2, 1] = mosaic[0::2, 1::2]
    rgb[1::2, 0::2, 1] = mosaic[1::2, 0::2]
    rgb[0::2, 0::2, 2] = mosaic[0::2, 0::2]
    estimate = convolve(mosaic, K_G, mode="mirror")
    rgb[0::2, 0::2, 1] = estimate[0::2, 0::2]
    rgb[1::2, 1::2, 1] = estimate[1::2, 1::2]
    estimate = convolve(mosaic, K_H, mode="mirror")
    rgb[1::2, 0::2, 0] = estimate[1::2, 0::2]
    rgb[0::2, 1::2, 2] = estimate[0::2, 1::2]
    estimate = convolve(mosaic, K_V, mode="mirror")
    rgb[0::2, 1::2, 0] = estimate[0::2, 1::2]
    rgb[1::2, 0::2, 2] = estimate[1::2, 0::2]
    estimate = convolve(mosaic, K_D, mode="mirror")
    rgb[0::2, 0::2, 0] = estimate[0::2, 0::2]
    rgb[1::2, 1::2, 2] = estimate[1::2, 1::2]
    return rgb
