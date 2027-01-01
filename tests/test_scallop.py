"""Plain assert-based tests for the Scallop algorithm (scallop.py).

Run with: python tests/test_scallop.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, minimum_filter
from scipy.spatial import cKDTree

import scallop
from algorithms import level_clearing_surface
from scallop import (compute_scallop_toolpath, start_distance, surface_distance,
                     trace_rings)
from tool import Tool

FAILURES = []


def check(name, cond):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}")
    if not cond:
        FAILURES.append(name)


PX = 0.1                 # mm per pixel
BALL = Tool("Ball", 3.0)


def ramp(n, angle_deg, heading=0.0):
    """A plane through the centre pixel's zero, in mm, and its offsets."""
    y, x = (np.mgrid[:n, :n] - n // 2) * PX
    return (np.tan(np.radians(angle_deg))
            * (x * np.cos(heading) + y * np.sin(heading))).astype(np.float32), x, y


def domes(n=400, depth=8.0, seed=1, count=9):
    """Domes with near-vertical feet on flat ground, as a normalised map."""
    size = n * PX
    y, x = np.mgrid[:n, :n] * PX
    h = np.zeros((n, n))
    rng = np.random.default_rng(seed)
    for _ in range(count):
        a, b = rng.random(2) * size
        r = rng.uniform(0.08, 0.18) * size
        h = np.maximum(h, np.sqrt(np.maximum(0, r * r - (x - a) ** 2 - (y - b) ** 2)))
    return (1.0 - np.minimum(h / depth, 1.0)).astype(np.float32)


def run(dm, step=0.3, depth=8.0, levels=65536, tool=BALL, **kw):
    size = dm.shape[1] * PX, dm.shape[0] * PX
    return compute_scallop_toolpath(dm, levels, tool, step, depth, *size, **kw)


def dense(tp, spacing=0.03):
    out = []
    for seg in tp.segments:
        a = np.asarray(seg)
        for p, q in zip(a[:-1], a[1:]):
            n = int(np.ceil(np.linalg.norm(q - p) / spacing)) + 1
            out.append(p + np.linspace(0, 1, n)[:, None] * (q - p))
    return np.vstack(out)


def to_px(pts, H):
    return np.array([H - 1 - pts[:, 1] / PX, pts[:, 0] / PX])


def coverage(tp, z, where=None, pct=99.9):
    """Distance along which pct % of the surface's pixels find the path."""
    H = z.shape[0]
    r, c = np.nonzero(np.ones(z.shape, bool) if where is None else where)
    d, _ = cKDTree(dense(tp)).query(np.column_stack([c * PX, (H - 1 - r) * PX, -z[r, c]]))
    return np.percentile(d, pct)


def gouge(tp, z):
    """How far the path goes below the surface beyond what moving it
    sideways by the simplification tolerance explains."""
    pts = dense(tp)
    rc = to_px(pts, z.shape[0])
    at = lambda a: map_coordinates(a, rc, order=1, mode="nearest")
    slope = maximum_filter(z, 3) - minimum_filter(z, 3)
    return np.max(-pts[:, 2] - at(z) - scallop.SIMPLIFY_TOL_PX * at(slope))


# ── The distance solver ───────────────────────────────────────────────────
print("surface distance")
N = 201
everywhere = np.ones((N, N), dtype=bool)
point = np.full((N, N), np.inf)
point[N // 2, N // 2] = 0.0
for angle, mean_max in ((0, 0.005), (45, 0.006), (75, 0.015)):
    z, x, y = ramp(N, angle, 0.4)
    exact = np.sqrt(x ** 2 + y ** 2 + z.astype(float) ** 2)
    got = surface_distance(z, PX, everywhere, point)
    far = exact > 2.0
    err = got[far] / exact[far] - 1.0
    check(f"plane at {angle}°: never too short", err.min() > -1e-4)
    check(f"plane at {angle}°: mean error below {mean_max:.1%}", err.mean() < mean_max)

rng = np.random.default_rng(0)
bumpy = (gaussian_filter(rng.random((90, 110)), 3) * 60).astype(np.float32)
mask = gaussian_filter(rng.random((90, 110)), 4) > 0.49
start = np.where(mask & (rng.random((90, 110)) < 0.002), 0.0, np.inf)
compiled = surface_distance(bumpy, PX, mask, start)
scallop.USE_NUMBA = False
plain = surface_distance(bumpy, PX, mask, start)
scallop.USE_NUMBA = True
check("with and without numba agree",
      np.array_equal(np.isfinite(compiled), np.isfinite(plain))
      and np.max(np.abs(plain[np.isfinite(plain)] - compiled[np.isfinite(plain)])) < 2e-3)
check("nothing outside the mask is reached", np.isinf(compiled[~mask]).all())

wall = np.ones((41, 41), dtype=bool)
wall[:35, 20] = False
start = np.full((41, 41), np.inf)
start[5, 5] = 0.0
d = surface_distance(np.zeros((41, 41), np.float32), PX, wall, start)
check("the way goes round a hole, not across it", d[5, 35] > 1.9 * 30 * PX)

# ── Ring spacing ──────────────────────────────────────────────────────────
print("ring spacing")


def crossings(z, step, start_depth, row=None):
    """Column positions (mm) at which the rings cross the middle row."""
    region = np.ones(z.shape, dtype=bool)
    field, from_edge, _ = start_distance(z, PX, region, start_depth)
    rings = trace_rings(field, from_edge, step, z, start_depth)
    row = z.shape[0] // 2 + 0.5
    xs = []
    for c in rings.pieces:
        hit = np.flatnonzero((c[:-1, 0] - row) * (c[1:, 0] - row) < 0)
        t = (row - c[hit, 0]) / (c[hit + 1, 0] - c[hit, 0])
        xs.extend((c[hit, 1] + t * (c[hit + 1, 1] - c[hit, 1])) * PX)
    return np.sort(xs)


flat = np.zeros((120, 120), np.float32)
gaps = np.diff(crossings(flat, 0.7, None))
check("flat: rings a step-over apart up to the middle",
      np.all(np.abs(np.delete(gaps, len(gaps) // 2) - 0.7) < 0.01)
      and gaps[len(gaps) // 2] < 1.4)
z45 = ramp(121, 45)[0]
gaps = np.diff(crossings(z45, 0.7, 0.03))
check("45° slope: step-over / √2 apart in XY", np.all(np.abs(gaps - 0.7 / 2 ** 0.5) < 0.01))
z85 = ramp(121, 85)[0]
xs = crossings(z85, 0.3, 0.03)
length = 12.0 / np.cos(np.radians(85))
check("85° wall: every ring is there although several pass between two pixels",
      abs(len(xs) - length / 0.3) <= 2)

# ── Whole steps: coverage, no gouging ─────────────────────────────────────
print("coverage")
dm = domes()
z = level_clearing_surface(dm, BALL, 1 / PX, 8.0)[0] * 8.0
edge = run(dm)
line = run(dm, start_depth_mm=5.0)
for name, tp in (("region edge", edge), ("depth contour", line)):
    check(f"{name}: 99.9 % of the surface within half a step plus half a pixel",
          coverage(tp, z) < 0.15 + 0.5 * PX)
    check(f"{name}: nothing farther than half a step plus 1.5 pixels",
          coverage(tp, z, pct=100) < 0.15 + 1.5 * PX)
    check(f"{name}: never below the surface", gouge(tp, z) < 8 / 65535 + 0.005)
    check(f"{name}: consecutive rings are linked, not lifted over",
          tp.metadata['n_links'] > 0.5 * tp.metadata['n_rings'] / 2)
# What a 3 mm ball leaves standing, by exact geometry: from each point of the
# reachable surface, the distance to the nearest ball centre beyond R.
reach = edge.accessible * 8.0
rr, cc = np.mgrid[10:390:3, 10:390:3].reshape(2, -1)
surface = np.column_stack([cc * PX, (399 - rr) * PX, -reach[rr, cc]])
cusp = 1.5 - np.sqrt(1.5 ** 2 - 0.15 ** 2)
for name, tp in (("region edge", edge), ("depth contour", line)):
    left = cKDTree(dense(tp) + (0, 0, 1.5)).query(surface)[0] - 1.5
    check(f"{name}: creases are finished too (99 % within a cusp and a third of a pixel)",
          tp.metadata['n_creases'] > 0 and np.percentile(left, 99) < cusp + PX / 3)
check("no crease passes on a smooth dome", run(
    (1 - np.exp(-((np.mgrid[:200, :200] - 99.5) ** 2).sum(0) / 5000)).astype(np.float32)
    ).metadata['n_creases'] == 0)
noisy = np.clip(domes(300) * 0.9 + 0.1 * gaussian_filter(rng.random((300, 300)), 1.5),
                0, 1).astype(np.float32)
z_noisy = level_clearing_surface(noisy, BALL, 1 / PX, 8.0)[0] * 8.0
tp = run(noisy, start_depth_mm=4.0)
check("rough surface: covered", coverage(tp, z_noisy) < 0.15 + PX)
check("rough surface: never below it", gouge(tp, z_noisy) < 0.01)
coarse = (np.round(dm * 255) / 255).astype(np.float32)
z_c = level_clearing_surface(coarse, BALL, 1 / PX, 8.0)[0] * 8.0
tp = run(coarse, levels=256)
check("8-bit source: covered", coverage(tp, z_c) < 0.15 + PX)

# ── Ring start ────────────────────────────────────────────────────────────
print("ring start")
at_start = [s for s in line.segments
            if abs(s[0][2] + 5.0) < 0.02 and np.ptp([p[2] for p in s]) < 0.05 and len(s) > 8]
check("depth contour: its first rings are level at the start depth", len(at_start) >= 1)
none = run(np.full((80, 80), 0.25, np.float32), start_depth_mm=6.0)
check("a start depth without a contour warns and starts at the edge",
      any("no contour" in w for w in none.metadata['warnings']) and none.segments)
two = np.full((100, 200), 1.0, np.float32)
two[:, :90] = np.linspace(0.1, 0.9, 90)
gate_ref = two.copy()
gate_ref[:, :80] = 0.0
gate_ref[20:80, 120:180] = 0.0
tp = run(two, start_depth_mm=4.0, prior_reference=gate_ref, work_surface_tol=0.05)
pts = dense(tp)
check("a part of the region the contour misses is still covered",
      (pts[:, 0] > 13).any() and not any("no contour" in w for w in tp.metadata['warnings']))

# ── Cut direction ─────────────────────────────────────────────────────────
print("cut direction")


def turn(seg):
    a = np.asarray(seg)
    return np.sum(a[:-1, 0] * a[1:, 1] - a[1:, 0] * a[:-1, 1])


plate = np.full((120, 120), 0.5, np.float32)
# Rings from the edge inward leave the uncut material inside: on the right
# of a clockwise ring.
rings = [turn(s) for s in run(plate, cut_direction="Climb").segments
         if s[0][:2] == s[-1][:2] and abs(turn(s)) > 1]
check("Climb: uncut material on the right", len(rings) > 5 and max(rings) < 0)
rings = [turn(s) for s in run(plate, cut_direction="Conventional").segments
         if s[0][:2] == s[-1][:2] and abs(turn(s)) > 1]
check("Conventional: on the left", len(rings) > 5 and min(rings) > 0)
cone_y, cone_x = (np.mgrid[:160, :160] - 79.5) * PX
cone = np.clip(0.1 + np.hypot(cone_x, cone_y) / 12, 0, 1).astype(np.float32)
tp = run(cone, start_depth_mm=4.0, cut_direction="Climb")
rings = [(s[0][2], turn(np.asarray(s) - (7.95, 7.95, 0))) for s in tp.segments
         if s[0][:2] == s[-1][:2] and len(s) > 8]
check("Climb from a contour: clockwise uphill, counter-clockwise downhill",
      all(t < 0 for zz, t in rings if zz > -3.8) and all(t > 0 for zz, t in rings if zz < -4.2)
      and len(rings) > 10)

# ── Region: Z range, Process Region, holes, Avoid air ─────────────────────
print("region")
tp = run(dm, z_range=(0.25, 0.75))
depths = -dense(tp)[:, 2]
check("Z range: no deeper than max", depths.max() <= 6.0 + 1e-4)
check("Z range: the floor at max is covered",
      coverage(tp, np.minimum(z, 6.0), where=z > 2.2) < 0.15 + PX)
cut = np.vstack([np.asarray(s) for s in tp.segments])
check("Z range: rings stay below min", np.mean(-cut[:, 2] < 1.9) < 0.01)
check("Z range: accessible is capped", tp.accessible.max() <= 0.75 + 1e-4)

prior = np.where(np.arange(400)[None, :] < 200, dm, 0.0).astype(np.float32)
for name, kw in (("residual", {}), ("reachable residual", {'subtract_unaccessible': True})):
    tp = run(dm, prior_reference=prior, previous_result=prior, work_surface_tol=0.01, **kw)
    xs = dense(tp)[:, 0]
    check(f"Process Region, {name}: only the residual half, grown by the tool",
          18.0 < xs.min() < 20.0 and xs.max() > 39.0)
check("Process Region with nothing left gives an empty path",
      run(dm, prior_reference=dm, previous_result=dm, work_surface_tol=0.01).segments == [])

air = run(dm, previous_result=prior, avoid_air=True)
check("Avoid air: nothing is cut where the stock is already at depth",
      np.mean(dense(air)[:, 0] < 17) < 0.02 and air.metadata['air_pruned_mm'] > 100)
plain = run(dm, previous_result=prior)
# Avoid air takes material up to a pixel thick sideways for air.
shift = maximum_filter(plain.result, 3) - minimum_filter(plain.result, 3)
check("Avoid air: the result differs by no more than a pixel sideways",
      np.max(np.abs(air.result - plain.result) - shift) < 0.003)
length = lambda tp: sum(np.linalg.norm(np.diff(np.asarray(s), axis=0), axis=1).sum()
                        for s in tp.segments)
check("Avoid air over finished stock leaves next to nothing",
      length(run(dm, previous_result=plain.result, avoid_air=True)) < 0.005 * length(plain))

# ── Warnings and limits ───────────────────────────────────────────────────
print("warnings")
text = lambda tp: " ".join(tp.metadata['warnings'])
check("uncut stock deeper than Max step-down warns",
      "Max step-down" in text(run(dm, max_step_down_mm=2.0)))
rough = np.clip(minimum_filter(dm, 7) - 0.05, 0, 1)
check("after roughing it doesn't, steep walls included",
      "Max step-down" not in text(run(dm, max_step_down_mm=2.0, previous_result=rough)))
check("a step-over below two pixels warns", "pixels" in text(run(plate, step=0.15)))
try:
    run(plate, step=0.0)
    check("a zero step-over is refused", False)
except ValueError:
    check("a zero step-over is refused", True)
wide = compute_scallop_toolpath(dm, 65536, BALL, 0.5, 8.0, 40.0, 20.0, origin="Center")
pts = dense(wide)
check("non-square pixels and a centred origin",
      abs(pts[:, 0].min() + 20) < 0.3 and abs(pts[:, 1].max() - 10) < 0.3)
check("the same inputs give the same path", run(dm).segments == edge.segments)
for tool in (Tool("End Mill", 3.0), Tool("V-Bit", 6.0, 60.0)):
    check(f"{tool.profile}: computes", len(run(dm, step=0.6, tool=tool).segments) > 10)

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S):")
    for name in FAILURES:
        print(f"  - {name}")
    sys.exit(1)
print("All checks passed.")
