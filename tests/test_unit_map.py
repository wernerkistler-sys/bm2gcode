"""Tests for unit_map.py and the uint16 maps of ToolPath and the erosion cache.
Run: python tests/test_unit_map.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

import algorithms as A
import unit_map
from erosion_cache import ErosionCache
from scallop import compute_scallop_toolpath
from tool import Tool
from toolpath import ToolPath

FAILURES = []


def check(name, cond):
    if cond:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name}")
        FAILURES.append(name)


STEP = 1.0 / unit_map.SCALE
rng = np.random.default_rng(0)

print("encode / decode")
v = rng.random((1500, 300)).astype(np.float32)     # several encode bands
q = unit_map.encode(v)
d = unit_map.decode(q)
check("codes are uint16", q.dtype == np.uint16 and q.shape == v.shape)
check("decoded float32", d.dtype == np.float32)
check("within half a code step", np.abs(d.astype(np.float64) - v).max() <= 0.5 * STEP + 1e-9)
check("0 and 1 are exact", unit_map.decode(unit_map.encode(np.array([0.0, 1.0]))).tolist() == [0.0, 1.0])
check("encoding the decoded values gives the same codes", np.array_equal(unit_map.encode(d), q))
check("values outside [0, 1] are clipped",
      unit_map.encode(np.array([-0.5, 1.5])).tolist() == [0, unit_map.SCALE])
check("codes pass through encode unchanged", unit_map.encode(q) is q)
check("banded encode equals one pass",
      np.array_equal(q, np.rint(np.clip(v.astype(np.float64), 0, 1) * unit_map.SCALE).astype(np.uint16)))
qq, dd = unit_map.quantize(v)
check("quantize gives the codes and their values", np.array_equal(qq, q) and np.array_equal(dd, d))

print("ToolPath maps")
tp = ToolPath(segments=[[(0.0, 0.0, 0.0)]], result=v, accessible=q)
check("result is stored as codes", tp.result_u16.dtype == np.uint16)
check("result reads as float32 within half a step",
      tp.result.dtype == np.float32 and np.abs(tp.result - v).max() <= 0.5 * STEP + 1e-7)
check("codes assigned are kept, not copied", tp.accessible_u16 is q)
check("an unset map is None", tp.alpha is None and tp.alpha_u16 is None)
tp.result = None
check("assigning None clears it", tp.result is None and tp.result_u16 is None)
check("a default ToolPath has no maps", ToolPath().result is None and ToolPath().accessible_u16 is None)

print("erosion cache: a hit plans exactly as a miss, and as no cache")
N = 300
dm = zoom(gaussian_filter(np.random.default_rng(3).random((60, 60)), 3), N / 60, order=1)
dm = ((dm - dm.min()) / (dm.max() - dm.min())).astype(np.float32)
nop = lambda p, m: None
ball, em, vb = (Tool(profile="Ball", diameter_mm=3.0), Tool(profile="End Mill", diameter_mm=4.0),
                Tool(profile="V-Bit", diameter_mm=6.0, vbit_angle_deg=60.0))
cases = {
    "Raster": lambda c, k: A.compute_raster_toolpath(dm, 256, ball, 1.0, 3.0, 8.0, 30.0, 30.0,
                                                     "Horizontal", progress=nop,
                                                     erosion_cache=c, erosion_cache_key=k),
    "Contour": lambda c, k: A.compute_contour_toolpath(dm, 256, ball, 1.0, 8.0, 30.0, 30.0,
                                                       progress=nop, erosion_cache=c,
                                                       erosion_cache_key=k),
    "Scallop": lambda c, k: compute_scallop_toolpath(dm, 256, ball, 0.6, 8.0, 30.0, 30.0,
                                                     erosion_cache=c, erosion_cache_key=k),
    "Pocket": lambda c, k: A.compute_pocket_toolpath(dm, 256, em, 1.6, 3.0, 8.0, 30.0, 30.0,
                                                     "Zig-Zag (0°)", target_z_mm=4.0,
                                                     progress=nop, erosion_cache=c,
                                                     erosion_cache_key=k),
    "Level Clearing": lambda c, k: A.compute_level_clearing_toolpath(
        dm, 256, em, 1.6, 1.0, 8.0, 30.0, 30.0, "Zig-Zag (0°)", progress=nop,
        erosion_cache=c, erosion_cache_key=k),
    "V-Carving": lambda c, k: A.compute_vcarve_toolpath(dm, 256, vb, 8.0, 30.0, 30.0,
                                                        threshold_mm=2.0, progress=nop,
                                                        erosion_cache=c, erosion_cache_key=k),
}
for name, run in cases.items():
    key = (name, 1)
    cache = ErosionCache()
    none = run(None, None)
    miss = run(cache, key)
    hit = run(cache, key)
    check(f"{name}: miss, hit and no cache give the same path",
          none.segments == miss.segments == hit.segments)
    check(f"{name}: and the same maps",
          np.array_equal(none.result_u16, hit.result_u16)
          and np.array_equal(none.accessible_u16, hit.accessible_u16))
    check(f"{name}: the cache holds codes",
          all(a.dtype == np.uint16 for a in cache[key]))
check("Raster's step shares the cache's accessible codes",
      cases["Raster"](cache := ErosionCache(), ("r", 2)).accessible_u16 is cache[("r", 2)][1])

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S):")
    for name in FAILURES:
        print(f"  - {name}")
    sys.exit(1)
print("All checks passed.")
