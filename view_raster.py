"""Screen-resolution rasters for the 2-D view (no Tk code).

The view's axes are in full-resolution canvas pixels (column/row centres, as
imshow places an array by default), so the toolpath overlays, zoom, pan and
the coordinate readout all work in canvas pixels. What is drawn is only the
part of the canvas around the visible area, reduced to about the screen's
own resolution: blocks of f x f canvas pixels become one drawn pixel, with
f the largest whole number of canvas pixels per screen pixel. The block grid
is anchored at the canvas's pixel (0, 0), so the same canvas pixels make up
the same block whichever part is drawn, and panning doesn't shimmer.
"""
import math

import numpy as np

# Each side of the visible area is extended by this fraction of its size, so
# that a pan shows drawn canvas until the raster is refreshed.
MARGIN = 0.25

# Output block-rows per pass of block_reduce, which bounds its temporaries.
_BAND_BLOCK_ROWS = 64


def block_size(xlim, ylim, screen_px):
    """f for axes limits *xlim*, *ylim* (data coordinates, canvas pixels)
    drawn into an axes *screen_px* = (width, height) display pixels: the
    largest whole number of canvas pixels per screen pixel along both axes,
    at least 1."""
    span_x = abs(xlim[1] - xlim[0])
    span_y = abs(ylim[1] - ylim[0])
    per_px = min(span_x / max(screen_px[0], 1.0), span_y / max(screen_px[1], 1.0))
    return max(1, int(math.floor(per_px)))


def raster_window(xlim, ylim, shape, screen_px, margin=MARGIN):
    """The part of a canvas array of *shape* (H, W) to draw for axes limits
    *xlim*, *ylim* into an axes *screen_px* display pixels in size:
    (r0, r1, c0, c1, f), rows r0:r1 and columns c0:c1 in blocks of f x f
    pixels. The visible area is extended by *margin* of its size on each
    side; r0 and c0 are multiples of f, and r1 and c1 are too unless they
    stop at the canvas edge. None when no canvas pixel is in that area."""
    H, W = shape
    f = block_size(xlim, ylim, screen_px)
    x_lo, x_hi = sorted(xlim)
    y_lo, y_hi = sorted(ylim)
    mx, my = margin * (x_hi - x_lo), margin * (y_hi - y_lo)
    # Pixel i covers [i - 0.5, i + 0.5) in data coordinates.
    c0 = max(0, int(math.floor(x_lo - mx + 0.5)))
    c1 = min(W, int(math.ceil(x_hi + mx + 0.5)))
    r0 = max(0, int(math.floor(y_lo - my + 0.5)))
    r1 = min(H, int(math.ceil(y_hi + my + 0.5)))
    if c0 >= c1 or r0 >= r1:
        return None
    c0, r0 = (c0 // f) * f, (r0 // f) * f
    c1 = min(W, -(-c1 // f) * f)
    r1 = min(H, -(-r1 // f) * f)
    return r0, r1, c0, c1, f


def covers(drawn, xlim, ylim, shape, screen_px):
    """Whether the raster window *drawn* (raster_window's result, or None)
    still serves axes limits *xlim*, *ylim*: same block size, and every
    canvas pixel of the visible area inside it."""
    if drawn is None:
        return False
    visible = raster_window(xlim, ylim, shape, screen_px, margin=0.0)
    if visible is None:
        return True
    r0, r1, c0, c1, f = drawn
    v_r0, v_r1, v_c0, v_c1, v_f = visible
    return (v_f == f and r0 <= v_r0 and v_r1 <= r1 and c0 <= v_c0 and v_c1 <= c1)


def extent(window):
    """imshow's extent (left, right, bottom, top) for the reduced raster of
    *window*: its blocks at their canvas pixels' place, a last block that
    stops at the canvas edge drawn full size (clip it to the canvas)."""
    r0, r1, c0, c1, f = window
    nb, nc = -(-(r1 - r0) // f), -(-(c1 - c0) // f)
    return (c0 - 0.5, c0 + nc * f - 0.5, r0 + nb * f - 0.5, r0 - 0.5)


def block_reduce(arr, window, how="mean"):
    """*arr*'s pixels in *window* (raster_window's result), one value per
    block: the block's mean as float32 (how="mean"), or whether any of its
    pixels is set (how="any", for a bool array). With f = 1 the window
    itself, as a view of *arr*. A block cut short by the canvas edge takes
    the pixels it has."""
    r0, r1, c0, c1, f = window
    sub = arr[r0:r1, c0:c1]
    if f == 1:
        return sub
    nb, nc = -(-(r1 - r0) // f), -(-(c1 - c0) // f)
    col_starts = np.arange(0, c1 - c0, f)
    if how == "any":
        out = np.empty((nb, nc), dtype=bool)
    elif how == "mean":
        out = np.empty((nb, nc), dtype=np.float32)
        col_counts = np.diff(np.append(col_starts, c1 - c0)).astype(np.float32)
    else:
        raise ValueError(f"unknown reduction {how!r}")
    for b0 in range(0, nb, _BAND_BLOCK_ROWS):
        b1 = min(nb, b0 + _BAND_BLOCK_ROWS)
        band = sub[b0 * f:min(b1 * f, r1 - r0)]
        row_starts = np.arange(0, band.shape[0], f)
        if how == "any":
            rows = np.logical_or.reduceat(band, row_starts, axis=0)
            out[b0:b1] = np.logical_or.reduceat(rows, col_starts, axis=1)
        else:
            rows = np.add.reduceat(band, row_starts, axis=0, dtype=np.float32)
            sums = np.add.reduceat(rows, col_starts, axis=1)
            row_counts = np.diff(np.append(row_starts, band.shape[0])).astype(np.float32)
            out[b0:b1] = sums / (row_counts[:, None] * col_counts[None, :])
    return out
