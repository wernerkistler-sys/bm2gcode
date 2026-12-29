"""Plain assert-based tests for cutting_load.py: the load and wall contact
simulated along a toolpath, checked against geometry.

Run with: python tests/test_cutting_load.py
"""
import math
import os
import sys
import tracemalloc

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cutting_load as CL
import unit_map
from dressup import RampSettings
from tool import Tool
from toolpath import ToolPath

FAILURES = []


def check(name, cond):
    if cond:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name}")
        FAILURES.append(name)


def close(a, b, rel=0.05):
    return abs(a - b) <= rel * abs(b)


SIZE = 60.0
EM = Tool("End Mill", 6.0)
R, DELTA = 3.0, 0.1


def path(*segments, px=10):
    n = int(SIZE * px)
    return ToolPath(segments=[list(s) for s in segments],
                    result=np.zeros((n, n), np.float32))


def simulate(tp, tool=EM, max_depth=10.0, **kw):
    return CL.simulate_load(tp, tool, (SIZE, SIZE), "Bottom-Left", max_depth, **kw)


def line(angle, along0, along1, across, z):
    """A straight cut through the stock's middle, turned by *angle*."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    m = SIZE / 2
    return [(m + a * c - across * s, m + a * s + across * c, z)
            for a in (along0, along1)]


def middle(trace, segment, n_segments):
    """The records in the middle half of cut *segment* (2 points each)."""
    p = trace.position - 2 * segment
    return (trace.kind == CL.CUT) & (p > 0.25) & (p < 0.75)


# Overlap of a circle of radius R + DELTA with the half plane beyond a wall
# tangent to the tool, and with the outside of a slot ending in a half circle.
OUTER = R + DELTA
SEGMENT = OUTER ** 2 * math.acos(R / OUTER) - R * math.sqrt(OUTER ** 2 - R ** 2)
DEAD_END = math.pi * (OUTER ** 2 - R ** 2) / 2 + SEGMENT

print("load")
for angle in (0, 17):
    for stepover in (0.25, 0.5):
        tr = simulate(path(line(angle, -20, 20, 0, -2), line(angle, -20, 20, 6 * stepover, -2)))
        m = middle(tr, 1, 2)
        check(f"{stepover:.0%} stepover at {angle}° removes its cross-section",
              close(tr.load[m].mean(), 12 * stepover) and tr.load[m].std() < 0.05 * 12 * stepover)
    tr = simulate(path(line(angle, -20, 20, 0, -2)))
    m = middle(tr, 0, 1)
    check(f"a full slot at {angle}° reads 100 %",
          close(CL.load_percent(tr, EM, 2.0)[m].mean(), 100.0))
check("the deepest cut found is the depth", close(tr.max_depth_of_cut, 2.0, 1e-3))
tr = simulate(path(line(0, -20, 20, 0, -2), line(0, 20, -20, 0, -2)))
check("a second pass over the same path removes nothing",
      tr.load[middle(tr, 1, 2)].max() == 0.0)

prior = unit_map.encode(np.full((600, 600), 0.15, np.float32))
tr = simulate(path(line(0, -20, 20, 0, -2)), prior_codes=prior)
check("material the previous step removed is gone",
      close(tr.load[middle(tr, 0, 1)].mean(), 6 * 0.5, 0.05))
half = np.zeros((600, 600), np.float32)
half[:300] = 1.0       # the image's upper half, large y
tr = simulate(path([(30, 10, -2), (30, 50, -2)]), prior_codes=unit_map.encode(half))
cut = tr.kind == CL.CUT
check("the previous result's top row is the stock's far side",
      tr.load[cut & (tr.points[:, 1] > 36)].max() == 0.0
      and close(tr.load[cut & (tr.points[:, 1] > 14) & (tr.points[:, 1] < 24)].mean(), 12.0))
tr = simulate(path(line(0, -20, 20, 0, -15)))
check("cuts below Max cut depth are not clipped",
      close(tr.load[middle(tr, 0, 1)].mean(), 90.0))

for tool, depth in ((Tool("Ball", 6.0), 2.0), (Tool("V-Bit", 12.0, 60.0), 4.0),
                    (Tool("Custom", 6.0, profile_curve=((0.0, 0.0), (1.0, 0.0), (3.0, 2.0))), 3.0)):
    tr = simulate(path(line(17, -20, 20, 0, -depth)), tool)
    check(f"a {tool.profile} slot matches its profile",
          close(tr.load[middle(tr, 0, 1)].mean(), CL.full_slot_area(tool, depth)))
check("V-bit slot area is the triangle's",
      close(CL.full_slot_area(Tool("V-Bit", 12.0, 60.0), 4.0), 16 * math.tan(math.radians(30)), 1e-3))

print("wall contact")
for angle in (0, 20):
    tr = simulate(path(*(line(angle, -15, 15, 0, -z) for z in (2, 4, 6))))
    m = middle(tr, 2, 3)
    last = tr.contact[(tr.kind == CL.CUT) & (tr.position > 4.99)].max()
    check(f"tool-width slot at {angle}°: both walls along it",
          close(tr.contact[m].mean(), 12 * SEGMENT))
    check("... and the end wall at the dead end", close(last, 6 * DEAD_END))
    end = (tr.kind == CL.CUT) & (tr.position > 4.5)
    check("... while the load stays flat",
          tr.load[end].max() < 1.05 * tr.load[m].mean())

# Passes that widen a pocket towards one wall, on three levels.
passes = [line(20, -15, 15, a, -z) for z in (2, 4, 6) for a in (0, 3, 6)]
tr = simulate(path(*passes))
check("wall contact grows with every level",
      all(close(tr.contact[middle(tr, 3 * k + 2, 9)].mean(), 2 * (k + 1) * SEGMENT)
          for k in range(3)))
check("a wall that the next pass removes counts, one level high, while it stands",
      all(close(tr.contact[middle(tr, 3 * k + 1, 9)].mean(), 2 * SEGMENT)
          for k in range(3)))
check("the first pass has a wall on both sides",
      close(tr.contact[middle(tr, 0, 9)].mean(), 4 * SEGMENT))
# A cut that stops inside uncut stock, which a later cut goes on to remove.
tr = simulate(path([(15, 30, -2), (30, 30, -2)], [(45, 30, -2), (15, 30, -2)]))
stop = tr.contact[(tr.kind == CL.CUT) & (tr.position > 0.99) & (tr.position <= 1)].max()
check("a stop in uncut stock is a dead end", close(stop, 2 * DEAD_END))
# One long cut around many bends, longer than a kernel call.
chunk, CL._CHUNK = CL._CHUNK, 97
small = simulate(path([(15, 20, -2), (45, 20, -2), (45, 26, -2), (15, 26, -2)]))
CL._CHUNK = chunk
whole = simulate(path([(15, 20, -2), (45, 20, -2), (45, 26, -2), (15, 26, -2)]))
check("the result does not depend on the chunk size",
      np.array_equal(small.contact, whole.contact) and np.allclose(small.load, whole.load)
      and np.array_equal(small.points, whole.points))

print("moves, grid and memory")
ramp = RampSettings(enabled=True, angle_deg=5.0, max_length_mm=15.0, feed_pct=50.0)
tr = simulate(path(line(0, -20, 20, 0, -2)), ramp=ramp)
pct = CL.load_percent(tr, EM, 2.0, ramp_feed_pct=50.0)
check("ramps are simulated at their own feed",
      0 < pct[tr.kind == CL.RAMP].max() < 60 and tr.load[tr.kind == CL.RAMP].max() > 1)
tr = simulate(path([(10, 30, -2), (30, 30, -2), (30, 30, -4), (50, 30, -4)]))
check("a peck inside a cut counts as a plunge",
      np.any((tr.kind == CL.PLUNGE) & (tr.position > 1)))
check("an empty path has no trace", simulate(path()) is None)
g = CL.plan_grid((0, 0), (500, 500), 3.0, 0.1, (2500, 2500), (5.0, 5.0))
check("delta gets two pixels", g.px == 20 and g.delta_mm == 0.1)
g = CL.plan_grid((0, 0), (1000, 1000), 3.0, 0.1, (5000, 5000), (5.0, 5.0))
check("the cap coarsens the grid and raises delta",
      g.nbytes <= 2 * CL.MAX_CELLS and g.px == 10 and close(g.delta_mm, 0.2))

print("peak memory")
tp = path([(5, 5, -2), (5, 55, -2)], [(55, 5, -2), (55, 55, -2)])
simulate(tp)
tracemalloc.start()
grid_bytes = []
simulate(tp, prior_codes=prior, make_room=grid_bytes.append)
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
print(f"       {peak / 1e6:.1f} MB for a map of {grid_bytes[0] / 1e6:.1f} MB")
check("one map plus bounded buffers", peak < grid_bytes[0] + 12e6)

print("link to the moves")
linked = path([(10, 10, -1), (30, 10, -1), (30, 10, -3), (30, 30, -3)],
              [(40, 40, -2), (50, 40, -2), (50, 45, -2)])
link_ramp = RampSettings(enabled=True, angle_deg=10.0, max_length_mm=15.0)
tr = simulate(linked, ramp=link_ramp)
moves = list(linked.iter_indexed_moves(ramp=link_ramp))
check("a length for every move, 0 for rapids", len(tr.move_lengths) == len(moves) and all(
    abs(n - (CL.arc_lengths(p)[-1] if k in CL.KINDS else 0.0)) < 1e-9
    for n, (_, k, p) in zip(tr.move_lengths, moves)))
ok = len(set(tr.move_index.tolist())) < len(tr.move_index)      # the split descent
for n, start, a in zip(tr.move_index, tr.move_start, tr.move_vertex):
    p = np.array(moves[n][2])
    along = CL.arc_lengths(p)
    ok &= np.allclose([np.interp(start, along, p[:, i]) for i in range(3)],
                      tr.points[a], atol=1e-3)
check("polylines start where the link says", ok)

print("numpy kernel")
for tool in (EM, Tool("Ball", 6.0)):
    tp = path(line(17, -4, 4, 0, -2), line(17, -4, 4, 3, -3))
    a = simulate(tp, tool)
    CL.USE_NUMBA = False
    b = simulate(tp, tool)
    CL.USE_NUMBA = True
    check(f"same result as the compiled one ({tool.profile})",
          np.array_equal(a.load, b.load) and np.array_equal(a.contact, b.contact))

print("drawing")
tr = simulate(path(*(line(0, -15, 15, 0, -z) for z in (2, 4, 6)), ))
vmax = float(tr.contact.max())
lines, values = CL.colour_runs(tr, tr.contact, vmax)
check("the dead end keeps its colour", values.max() > 0.95 * vmax)
check("few lines for a simple path", len(lines) < 60)
total = sum(np.linalg.norm(np.diff(l, axis=0), axis=1).sum() for l in lines)
feed = sum(np.linalg.norm(np.diff(tr.points[a:b], axis=0), axis=1).sum()
           for a, b in zip(tr.stretches, tr.stretches[1:]))
check("the lines cover every feed move once", close(total, feed, 1e-3))
seg = tr.position >= 4
lines, _ = CL.colour_runs(tr, tr.contact, vmax, visible=seg)
check("only visible stretches are drawn",
      lines and min(l[:, 2].min() for l in lines) == -6 and
      not any(np.allclose(l[:, 2], -2) and len(l) > 1 and np.ptp(l[:, 0]) > 1 for l in lines))

print("contact jumps")
check("straight wall contact", close(CL.wall_contact_volume(EM, 2.0, DELTA), 2 * SEGMENT, 1e-9))
for angle in (0, 20):
    tr2 = simulate(path(*(line(angle, -15, 15, 0, -z) for z in (2, 4, 6))))
    p = tr2.points[CL.contact_jumps(tr2, EM, 2.0)]
    goal = np.array(line(angle, -15, 15, 0, 0)[1][:2])
    check(f"every level's dead end at {angle}°, and nothing else",
          sorted(np.round(p[:, 2]).tolist()) == [-6, -4, -2]
          and np.all(np.hypot(*(p[:, :2] - goal).T) < 0.3))
# Out and back in one cut: the turning point falls back instead of ending.
tr2 = simulate(path([(15, 30, -2), (45, 30, -2), (15, 30, -2)]))
p = tr2.points[CL.contact_jumps(tr2, EM, 2.0)]
check("a turn at a dead end counts", any(abs(q[0] - 45) < 0.3 for q in p))
# The second cut comes in from the cleared middle and joins the wall.
tr2 = simulate(path([(15, 30, -2), (45, 30, -2)], [(15, 27, -2), (45, 27, -2)],
                    [(20, 27, -2), (25, 30, -2), (40, 30, -2)]))
p = CL.contact_jumps(tr2, EM, 2.0)
check("joining a wall and staying on it is no jump",
      not np.any((tr2.position[p] >= 4) & (tr2.position[p] < 5.9)))
# A round pocket cut as a coarse polygon: contact ripples along its wall.
ring = [(30 + 12 * math.cos(a), 30 + 12 * math.sin(a), -2)
        for a in np.linspace(0, 2 * math.pi, 25)]
tr2 = simulate(path(ring))
check("the ripple along a polygonal wall is no jump", len(CL.contact_jumps(tr2, EM, 2.0)) == 0)
# The slot's upper 4 mm are gone, so its walls are lower than its depth.
low = unit_map.encode(np.full((600, 600), 0.4, np.float32))
tr2 = simulate(path(line(20, -15, 15, 0, -6)), prior_codes=low)
check("a dead end between low walls counts, with their height",
      len(CL.contact_jumps(tr2, EM, 2.0)) == 1 and close(tr2.wall.max(), 2.0, 0.01))
empty = simulate(path(line(0, -20, 20, 0, -2)))
check("no jump above an unreachable floor", len(CL.contact_jumps(empty, EM, 1e9)) == 0)
rng = np.random.default_rng(0)
lines, _ = CL.colour_runs(tr, rng.random(len(tr.load)), 1.0, max_runs=20)
check("max_runs bounds the number of lines", len(lines) <= 40)

check("reference step-down: the step's own",
      CL.reference_step_down({'stepdown_mm': 1.5}, 9.0) == 1.5)
check("... Level Clearing's largest spacing",
      CL.reference_step_down({'levels_mm': [1.0, 3.0, 4.0]}, 9.0) == 2.0)
check("... else the deepest cut", CL.reference_step_down({'stepdown_mm': 0.0}, 9.0) == 9.0)


class Cancelled(Exception):
    pass


def cancel(pct, msg=""):
    if pct > 20:
        raise Cancelled


try:
    simulate(tp, progress=cancel)
    check("cancelling propagates", False)
except Cancelled:
    check("cancelling propagates", True)

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S):")
    for f in FAILURES:
        print(f"  - {f}")
    sys.exit(1)
else:
    print("All checks passed.")
