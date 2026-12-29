"""Plain assert-based tests for feed_schedule.py: feeds lowered at high load
and wall hits, and their use by ToolPath.to_gcode/get_stats.

Run with: python tests/test_feed_schedule.py
"""
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import algorithms as A
import cutting_load as CL
import feed_schedule as FS
from dressup import BackoffSettings, RampSettings
from feed_schedule import FeedSettings
from tool import Tool
from toolpath import ToolPath

FAILURES = []


def check(name, cond):
    if cond:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name}")
        FAILURES.append(name)


SIZE = 60.0
EM = Tool("End Mill", 6.0)
FEED, PLUNGE, ACCEL = 800.0, 300.0, 300.0
BRAKE = ((FEED / 60) ** 2 - (0.4 * FEED / 60) ** 2) / (2 * ACCEL)


def path(*segments):
    n = int(SIZE * 10)
    return ToolPath(segments=[list(s) for s in segments],
                    result=np.zeros((n, n), np.float32))


def schedule(tp, step_down=2.0, feed=FEED, **kw):
    dress = {k: kw.pop(k) for k in ('ramp', 'backoff', 'arc') if k in kw}
    trace = CL.simulate_load(tp, EM, (SIZE, SIZE), "Bottom-Left", 10.0, **dress)
    return trace, FS.build(trace, FeedSettings(True, **kw), EM, step_down, feed,
                           PLUNGE, dress.get('ramp'), ACCEL)


def gcode_moves(text):
    """(start, end, feed, comment) of every G1 line; a G0 only moves."""
    pos, out = [0.0, 0.0, 0.0], []
    for l in text.splitlines():
        if not l.startswith(("G0", "G1")):
            continue
        new = list(pos)
        for axis, v in re.findall(r"([XYZ])(-?[\d.]+)", l.split(";")[0]):
            new["XYZ".index(axis)] = float(v)
        if l.startswith("G1"):
            out.append((tuple(pos), tuple(new),
                        float(re.search(r"F([\d.]+)", l).group(1)), l.partition(";")[2].strip()))
        pos = new
    return out


def feeds_at(moves, x, y, tol=1e-6):
    """Feeds of the horizontal moves through (x, y) along X."""
    return [f for a, b, f, _ in moves
            if abs(a[1] - y) < 0.01 and abs(b[1] - y) < 0.01
            and min(a[0], b[0]) - tol <= x <= max(a[0], b[0]) + tol and a[0] != b[0]]


print("load limit")
two = path([(10, 20, -2), (50, 20, -2)], [(10, 23, -2), (50, 23, -2)])
tr, fs = schedule(two, wall_feed_pct=100.0)
g = gcode_moves(two.to_gcode(FEED, plunge_rate=PLUNGE, feeds=fs))
check("a full slot runs at 70 % with a limit of 75 %", feeds_at(g, 30, 20) == [560.0])
check("a half stepover runs at full feed", feeds_at(g, 30, 23) == [800.0])
check("plunges keep the plunge rate", {f for *_, f, c in g if c == "plunge"} == {PLUNGE})
check("lowest feed is reported", fs.min_feed == 560.0 and "lowest feed 560 mm/min" in fs.describe())
_, off = schedule(two, wall_feed_pct=100.0, load_limit_pct=0.0)
check("both rules off: no spans, full feed", not off.spans and off.min_feed is None)
check("excess within the tolerance is accepted",
      FS._load_factors(np.array([0, 50, 75, 78, 80, 100, 150, 1e6]), 75.0).tolist()
      == [1, 1, 1, 1, .9, .7, .5, .1])

print("wall hits")
# A slot 1 mm wider than the tool: the second pass, along the other side,
# runs into the end wall.
slot = path([(10, 30, -2), (50, 30, -2)], [(10, 31, -2), (50, 31, -2), (30, 31, -2)])
tr, fs = schedule(slot, load_limit_pct=0.0)
dots = CL.contact_jumps(tr, EM, 2.0)
check("the slot has wall hits at its end", len(dots) and np.all(np.abs(tr.points[dots, 0] - 50) < 1))
g = gcode_moves(slot.to_gcode(FEED, feeds=fs))
start = min(a[0] for a, b, f, _ in g if f == 320.0 and b[1] == a[1])
dot_x = tr.points[dots, 0].min()
check("slow at least the slow-down and braking distance before",
      start <= dot_x - 2.0 - BRAKE + 0.01)
check("and at most two records more", start >= dot_x - 2.0 - BRAKE - 2.01 * CL.RECORD_MM)
check("full feed again after the hit",
      sorted(feeds_at(g, 40, 31)) == [800.0, 800.0])
check("nothing slower than the wall feed", min(f for *_, f, _ in g) == 320.0)
_, both = schedule(slot, load_limit_pct=75.0)
_, load_only = schedule(slot, wall_feed_pct=100.0)
v_wall, v_load, v_both = (x.vertex_factors(tr) for x in (fs, load_only, both))
check("the lower of both rules counts, not their product",
      abs(v_both.min() - 0.4) < 1e-6 and np.all(v_both <= np.minimum(v_wall, v_load) + 1e-6))

print("stretches")
# A cut 3 mm long into a wall, after a rapid from a cut that leaves the stock.
short = path([(10, 30, -2), (47, 30, -2)], [(30, 40, -2), (-5, 40, -2)],
             [(47, 31, -2), (50, 31, -2)])
tr, fs = schedule(short, load_limit_pct=0.0, slowdown_mm=10.0)
v = fs.vertex_factors(tr)
hit = CL.contact_jumps(tr, EM, 2.0)
last = tr.stretches[-2]
check("a slow-down never crosses a rapid",
      any(hit >= last) and np.all(v[hit[hit >= last]] <= 0.4 + 1e-6)
      and np.all(v[(tr.points[:, 1] == 40) & (tr.points[:, 0] < 10)] == 1))
f = np.array([1, .7, .7, 1, 1, .4, .4, 1, 1, 1, 1, 1.])
ds = np.full(12, 0.25)
check("short fast stretches take the higher feed next to them",
      FS._drop_short_fast(f, ds, np.zeros(12, int)).tolist()
      == [.7, .7, .7, .7, .7, .4, .4, 1, 1, 1, 1, 1])
check("but not one from another group",
      FS._drop_short_fast(f[:3], ds[:3], np.array([0, 1, 1])).tolist() == [1, .7, .7])

print("real path with dress-ups")
N = 600
yy, xx = np.mgrid[0:N, 0:N] / 10.0
u, w = (xx - 30) * .94 + (yy - 17) * .342, -(xx - 30) * .342 + (yy - 17) * .94
depth = np.zeros((N, N), np.float32)
depth[(abs(u) < 20) & (abs(w) < 3.6)] = 1
r = np.hypot(xx - 30, yy - 43)
depth[r < 12] = 1
depth[r < 3] = .4
tp = A.compute_level_clearing_toolpath(depth, 256, EM, 3.0, 2.0, 6.0, SIZE, SIZE,
                                       "Onion Skin (Inside-Out)")
ramp = RampSettings(enabled=True, angle_deg=10.0, max_length_mm=15.0, feed_pct=60.0)
dress = dict(ramp=ramp, backoff=BackoffSettings(enabled=True, distance_mm=0.5))
tr = CL.simulate_load(tp, EM, (SIZE, SIZE), "Bottom-Left", 6.0, **dress)
fs = FS.build(tr, FeedSettings(True), EM, 2.0, FEED, PLUNGE, ramp, ACCEL)
v = fs.vertex_factors(tr)
load = CL.load_percent(tr, EM, 2.0, FEED, PLUNGE, 60.0)
fed = tr.kind != CL.PLUNGE
check("load times feed stays within 5 % of the limit",
      load[fed].max() > 90 and (load * v)[fed].max() <= 75 * 1.05 + 1e-3)
check("plunges are never slowed", np.all(v[~fed] == 1))
check("every wall hit runs at the wall feed",
      np.all(v[CL.contact_jumps(tr, EM, 2.0)] <= 0.4 + 1e-6))
plain = list(tp.iter_moves(z_safe=5.0, **dress))
split = list(tp._iter_fed_moves(fs, 5.0, ramp, dress['backoff'], None))
on_path = True
added = 0
for (k0, p0), (k1, p1, factors) in zip(plain, split):
    on_path &= k0 == k1
    if factors is None:
        on_path &= p0 == p1
        continue
    on_path &= len(factors) == len(p1) - 1 and max(factors) <= 1.0
    kept = iter(p1)
    on_path &= all(q in kept for q in p0)      # every original point, in order
    on_path &= abs(CL.arc_lengths(p0)[-1] - CL.arc_lengths(p1)[-1]) < 1e-6
    added += len(p1) - len(p0)
check("split moves keep every point and the length", on_path and added > 0)
text = tp.to_gcode(FEED, plunge_rate=PLUNGE, feeds=fs, **dress)
g = gcode_moves(text)
ramps = [f for *_, f, c in g if c == "ramp"]
check("ramps never exceed the ramp feed", max(ramps) <= 480.0)
is_ramp = tr.kind == CL.RAMP
full = CL.load_percent(tr, EM, 2.0)
allowed = np.minimum(480.0, FEED * np.minimum(FS._load_factors(full, 75.0), 1.0))
check("ramp feed never above the adaptive one", np.all(480.0 * v[is_ramp] <= allowed[is_ramp] + 0.01))

print("ramps: the lower of ramp feed and adaptive feed")
# A ramp into a slot 5 mm long; its end wall is within reach of the
# slow-down, which so covers the ramp as well.
stub = path([(20, 30, -2), (25, 30, -2)])
for pct, wall, want in ((60.0, 40.0, 320.0), (30.0, 40.0, 240.0), (60.0, 80.0, 480.0)):
    rs = RampSettings(enabled=True, angle_deg=20.0, max_length_mm=15.0, feed_pct=pct)
    _, one = schedule(stub, ramp=rs, load_limit_pct=0.0, wall_feed_pct=wall, slowdown_mm=100.0)
    got = {f for *_, f, c in gcode_moves(stub.to_gcode(FEED, ramp=rs, feeds=one)) if c == "ramp"}
    check(f"ramp {pct:g} %, wall hits {wall:g} %: {want:g} mm/min", got == {want})
check("lowest feed in the G-code is the one reported",
      abs(min(f for *_, f, c in g if c != "plunge" and f != PLUNGE) - fs.min_feed) < 0.06)
check("the header names the settings", "; Adaptive feed: load limit 75 %" in text)
stats = tp.get_stats(FEED, 3000.0, 5.0, 1e9, plunge_rate=PLUNGE, feeds=fs, **dress)
flat = tp.get_stats(FEED, 3000.0, 5.0, 1e9, plunge_rate=PLUNGE, **dress)
minutes = sum(math.dist(a, b) / f for a, b, f, _ in g) + stats['rapid_distance_mm'] / 3000.0
check("the time estimate matches the F words", abs(stats['est_minutes'] - minutes) < 0.002 * minutes)
check("slower than without", stats['est_minutes'] > flat['est_minutes']
      and abs(stats['cut_distance_mm'] - flat['cut_distance_mm']) < 1e-3)

print("mismatched moves")
for name, kw in (("other dress-ups", {}),
                 ("another ramp", dict(dress, ramp=RampSettings(True, 20.0, 15.0)))):
    try:
        tp.to_gcode(FEED, feeds=fs, **kw)
        raised = False
    except ValueError:
        raised = True
    check(f"{name}: refused", raised)

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILED: {FAILURES}")
    sys.exit(1)
print("All checks passed.")
