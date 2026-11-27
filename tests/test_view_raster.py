"""Tests for view_raster.py: the screen-resolution rasters of the 2-D view.
Run: python tests/test_view_raster.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from view_raster import block_reduce, block_size, covers, extent, raster_window

FAILURES = []


def check(name, cond):
    if cond:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name}")
        FAILURES.append(name)


H, W = 1000, 1500
FULL_X, FULL_Y = (-0.5, W - 0.5), (H - 0.5, -0.5)   # imshow's default limits

print("block size")
check("the whole canvas into 300x200 px: 5 canvas px per screen px",
      block_size(FULL_X, FULL_Y, (300, 200)) == 5)
check("a canvas smaller than the screen: 1",
      block_size(FULL_X, FULL_Y, (3000, 2000)) == 1)
check("the smaller ratio of the two axes wins",
      block_size(FULL_X, FULL_Y, (300, 100)) == 5)
check("rounds down: 1500 px into 400 px and 1000 px into 250 px is 3",
      block_size(FULL_X, FULL_Y, (400, 250)) == 3)

print("raster window")
win = raster_window(FULL_X, FULL_Y, (H, W), (300, 200))
check("the whole canvas, zoomed out", win == (0, H, 0, W, 5))
win = raster_window((99.5, 199.5), (299.5, 199.5), (H, W), (100, 100))
r0, r1, c0, c1, f = win
check("zoomed in: one canvas px per screen px", f == 1)
check("the visible 100x100 px plus a quarter on each side",
      (r0, r1, c0, c1) == (175, 325, 75, 225))
win = raster_window((99.5, 499.5), (299.5, 99.5), (H, W), (100, 50))
r0, r1, c0, c1, f = win
check("block-aligned start", f == 4 and r0 % 4 == 0 and c0 % 4 == 0)
check("block-aligned end", r1 % 4 == 0 and c1 % 4 == 0)
check("holds the visible area", r0 <= 100 and r1 >= 300 and c0 <= 100 and c1 >= 500)
win = raster_window((1400.5, 1700.5), (H - 0.5, 800.5), (H, W), (300, 200))
check("stops at the canvas edge", win is not None and win[1] == H and win[3] == W)
check("nothing to draw beside the canvas",
      raster_window((2000, 2500), (500, 100), (H, W), (300, 200)) is None)
check("a view twice the canvas size draws the canvas at half the screen",
      raster_window((-750.5, 2249.5), (1499.5, -500.5), (H, W), (300, 200))[4] == 10)

print("covers")
drawn = raster_window((99.5, 499.5), (299.5, 99.5), (H, W), (100, 100))
check("the same view is covered", covers(drawn, (99.5, 499.5), (299.5, 99.5), (H, W), (100, 100)))
check("a small pan stays covered",
      covers(drawn, (119.5, 519.5), (309.5, 109.5), (H, W), (100, 100)))
check("a pan past the margin is not",
      not covers(drawn, (399.5, 799.5), (299.5, 99.5), (H, W), (100, 100)))
check("a zoom changing the block size is not",
      not covers(drawn, (199.5, 399.5), (249.5, 149.5), (H, W), (100, 100)))
check("nothing drawn yet is not", not covers(None, FULL_X, FULL_Y, (H, W), (300, 200)))

print("extent")
check("full blocks", extent((0, 1000, 0, 1500, 5)) == (-0.5, 1499.5, 999.5, -0.5))
check("a last block cut short is drawn full size",
      extent((0, 1000, 1497, 1500, 4)) == (1496.5, 1500.5, 999.5, -0.5))

print("block reduce")
rng = np.random.default_rng(0)
a = rng.random((H, W)).astype(np.float32)
win = (0, H, 0, W, 5)
red = block_reduce(a, win)
ref = a.reshape(H // 5, 5, W // 5, 5).mean(axis=(1, 3))
check("mean of whole blocks", red.shape == (200, 300) and np.allclose(red, ref, atol=1e-6))
check("float32", red.dtype == np.float32)
win = (8, 1000, 12, 1500, 8)          # 992 rows, 1488 cols: whole blocks of 8
red = block_reduce(a, win)
check("an offset window keeps its blocks",
      np.allclose(red[3, 7], a[8 + 24:8 + 32, 12 + 56:12 + 64].mean(), atol=1e-6))
win = (0, 1000, 1497, 1500, 4)
red = block_reduce(a, win)
check("a block cut short by the edge takes the pixels it has",
      red.shape == (250, 1) and np.allclose(red[0, 0], a[0:4, 1497:1500].mean(), atol=1e-6))
win = (0, 997, 0, 1500, 7)            # several bands of output rows, a short last row
red = block_reduce(a, win)
check("several bands give the same as one pass",
      np.allclose(red[100, 50], a[700:707, 350:357].mean(), atol=1e-6)
      and np.allclose(red[-1, 0], a[994:997, 0:7].mean(), atol=1e-6))
m = np.zeros((H, W), dtype=bool)
m[503, 702] = True                    # one pixel
red = block_reduce(m, (0, H, 0, W, 5), how="any")
check("any keeps a single set pixel", red.dtype == bool and red.sum() == 1 and red[100, 140])
view = block_reduce(a, (10, 20, 30, 40, 1))
check("f = 1 is the window itself, a view", view.base is a and view.shape == (10, 10))

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S):")
    for name in FAILURES:
        print(f"  - {name}")
    sys.exit(1)
print("All checks passed.")
