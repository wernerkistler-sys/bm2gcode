"""Maps of values in [0, 1] stored as uint16 (no Tk code).

A computed step's result, accessible and alpha maps (toolpath.ToolPath) and
the erosion cache's achievable-depth surfaces hold normalised depths in
[0, 1]. They are kept as uint16 codes, round(v * 65535), at half the memory
of float32, and decoded to float32 where they are read. One code step is
max depth / 65535: 0.15 um at 10 mm max depth, 0.76 um at 50 mm.

decode(encode(v)) differs from v by at most half a step; encode(decode(q))
gives back q exactly, so a map that is decoded, passed on unchanged and
encoded again keeps its codes. An algorithm that stores a surface it goes on
using works with quantize's decoded values, so that its result is the same
whether the surface was just computed or read back from a cache.
"""
import numpy as np

SCALE = 65535
_SCALE32 = np.float32(SCALE)

# Rows per pass of encode, which bounds its float temporaries.
_BAND_ROWS = 512


def encode(values):
    """uint16 codes of *values* (an array in [0, 1]; values outside are
    clipped), or *values* itself if it already holds uint16 codes."""
    values = np.asarray(values)
    if values.dtype == np.uint16:
        return values
    out = np.empty(values.shape, dtype=np.uint16)
    if values.ndim == 0 or values.shape[0] == 0:
        out[...] = np.rint(np.clip(values, 0.0, 1.0) * SCALE)
        return out
    for r0 in range(0, values.shape[0], _BAND_ROWS):
        band = np.clip(values[r0:r0 + _BAND_ROWS], 0.0, 1.0).astype(np.float64)
        band *= SCALE
        np.rint(band, out=band)
        out[r0:r0 + _BAND_ROWS] = band
    return out


def decode(codes):
    """float32 values of uint16 *codes*: codes / 65535."""
    return np.asarray(codes, dtype=np.uint16).astype(np.float32) / _SCALE32


def quantize(values):
    """(codes, decoded): *values* encoded, and the float32 values the codes
    stand for."""
    codes = encode(values)
    return codes, decode(codes)
