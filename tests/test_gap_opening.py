"""Plain assert-based tests for gap_opening.py: the depth-by-depth opening of
undercut gaps and the whole-gap filter built on it.

Run with: python tests/test_gap_opening.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy.ndimage import binary_opening

import gap_opening
from gap_opening import open_gaps, wide_gaps
from layers import Gaps

FAILURES = []


def check(name, cond):
    if cond:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name}")
        FAILURES.append(name)


rng = np.random.default_rng(1)
LEVELS = np.linspace(0.0, 1.0, 41)          # gap ends lie on these
SLICES = (LEVELS[:-1] + LEVELS[1:]) / 2     # depths between them


def random_gaps(H, W, p=0.6, kmax=3):
    pix, ceil, floor = [], [], []
    for i in range(H * W):
        if rng.random() < p:
            k = int(rng.integers(1, kmax + 1))
            z = np.sort(rng.choice(LEVELS, 2 * k, replace=False))
            for j in range(k):
                pix.append(i)
                ceil.append(z[2 * j])
                floor.append(z[2 * j + 1])
    return Gaps.from_lists((H, W), pix, ceil, floor)


def air(gaps, z):
    """Columns holding air at depth z."""
    m = np.zeros(gaps.shape[0] * gaps.shape[1], bool)
    m[gaps.pixel_index()[(gaps.ceil < z) & (gaps.floor > z)]] = True
    return m.reshape(gaps.shape)


def same(a, b):
    return (np.array_equal(a.offsets, b.offsets) and np.array_equal(a.ceil, b.ceil)
            and np.array_equal(a.floor, b.floor))


def with_numba(flag, fn, *args):
    old = gap_opening.USE_NUMBA
    gap_opening.USE_NUMBA = flag
    try:
        return fn(*args)
    finally:
        gap_opening.USE_NUMBA = old


try:
    import numba  # noqa: F401
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False


print("open_gaps: the opening of every depth slice")
cases = [(random_gaps(*rng.integers(3, 14, 2)), w) for _ in range(20) for w in (2, 3, 4)]
for flag in ((True, False) if HAVE_NUMBA else (False,)):
    name = "compiled" if flag else "numpy"
    check(f"{name}: equals binary_opening of each slice by a w x w square",
          all(all(np.array_equal(air(with_numba(flag, open_gaps, g, w), z),
                                 binary_opening(air(g, z), structure=np.ones((w, w), bool)))
                  for z in SLICES)
              for g, w in cases))
if HAVE_NUMBA:
    check("compiled and numpy give the same intervals",
          all(same(with_numba(True, open_gaps, g, w), with_numba(False, open_gaps, g, w))
              for g, w in cases))
g_big = random_gaps(40, 30)
full = open_gaps(g_big, 3)
old_words, old_slots = gap_opening._BAND_WORDS, gap_opening._NUMPY_BAND_SLOTS
gap_opening._BAND_WORDS, gap_opening._NUMPY_BAND_SLOTS = 200, 300
try:
    check("many small bands give the same intervals as one",
          same(with_numba(HAVE_NUMBA, open_gaps, g_big, 3), full)
          and same(with_numba(False, open_gaps, g_big, 3), full))
finally:
    gap_opening._BAND_WORDS, gap_opening._NUMPY_BAND_SLOTS = old_words, old_slots
check("width 1 returns the gaps themselves", open_gaps(g_big, 1) is g_big)
check("a canvas narrower than the block keeps no air",
      open_gaps(random_gaps(1, 9, p=1.0), 2).floor.size == 0)
_solid = Gaps.from_lists((4, 4), np.arange(16), np.full(16, 0.2), np.full(16, 0.6))
check("air wider than the block everywhere is kept unchanged", open_gaps(_solid, 2) is _solid)


print("wide_gaps: whole gaps that are wide at some depth")
# A 4 x 4 overhang with air from 0.5 down to 0.9, and above it at (1, 1)
# the same column's air reaching up to 0.1: thin there, but one gap with
# the wide air below. Beside it, a one-pixel line of air along column 6 at
# every depth, and at (0, 5) air at depths the overhang doesn't hold.
_pix, _ceil, _floor = [], [], []
for r in range(4):
    for c in range(4):
        _pix.append(r * 8 + c)
        _ceil.append(0.1 if (r, c) == (1, 1) else 0.5)
        _floor.append(0.9)
for r in range(8):
    _pix.append(r * 8 + 6)
    _ceil.append(0.2)
    _floor.append(0.8)
_pix.append(5)
_ceil.append(0.05)
_floor.append(0.3)
g_w = Gaps.from_lists((8, 8), _pix, _ceil, _floor)
kept = wide_gaps(g_w, 2)
check("a gap wide at some depth is kept whole, its thin top included",
      kept.counts[1, 1] == 1 and kept.ceil[kept.offsets[9]] == 0.1
      and kept.counts[:4, :4].sum() == 16)
check("a one-pixel line of air is dropped at every depth", kept.counts[:, 6].sum() == 0)
check("air beside an overhang at other depths is dropped", kept.counts[0, 5] == 0)
check("width 1 returns the gaps themselves", wide_gaps(g_w, 1) is g_w)
# Enclosed air one column wide beside wide air open below (floor 1.0): with
# the enclosed gaps marked, it must be wide among them alone.
_pix, _ceil, _floor = [], [], []
for r in range(8):
    for c in range(3):
        _pix.append(r * 8 + c)
        _ceil.append(0.4)
        _floor.append(1.0)
    _pix.append(r * 8 + 3)
    _ceil.append(0.4)
    _floor.append(0.8)
g_e = Gaps.from_lists((8, 8), _pix, _ceil, _floor)
_enc = g_e.floor < 1.0
check("enclosed air one column wide beside open air: kept among all air",
      wide_gaps(g_e, 2).counts[:, 3].sum() == 8)
_ke = wide_gaps(g_e, 2, _enc)
check("enclosed air one column wide beside open air: dropped among enclosed air",
      _ke.counts[:, 3].sum() == 0 and _ke.counts[:, :3].sum() == 24)
_pix2 = list(_pix) + [r * 8 + 4 for r in range(8)]
g_e2 = Gaps.from_lists((8, 8), _pix2, list(_ceil) + [0.5] * 8, list(_floor) + [0.7] * 8)
check("enclosed air two columns wide is kept among enclosed air",
      wide_gaps(g_e2, 2, g_e2.floor < 1.0).counts[:, 3:5].sum() == 16)
check("kept gaps are a subset of the input's",
      all(any(abs(kept.ceil[k] - g_w.ceil[j]) == 0 and kept.floor[k] == g_w.floor[j]
              for j in range(g_w.offsets[p], g_w.offsets[p + 1]))
          for p in range(64) for k in range(kept.offsets[p], kept.offsets[p + 1])))

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILED: {FAILURES}")
    sys.exit(1)
print("all ok")
