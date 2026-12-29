"""Adaptive feed: a lower feed rate where the tool is loaded most (no Tk code).

build turns a cutting_load.LoadTrace into a FeedSchedule, which
ToolPath.to_gcode and get_stats apply through their ``feeds`` parameter. Two
rules lower the feed, and the lower result counts:

- where the cutting load exceeds a limit, the feed falls so that load times
  feed stays at it;
- before and at every wall hit (cutting_load.contact_jumps, such as the dead
  end of a slot), the feed falls to a fixed share.

Both rules give a share of the cutting feed. A ramp runs at the lower of that
and its own ramp feed; the two reductions are not multiplied. The schedule
holds factors of the move's own feed rate, never above 1. Vertical descents
keep the plunge rate.
"""
from dataclasses import dataclass

import numpy as np

import cutting_load as CL

STEP = 0.1            # load factors are multiples of this
TOLERANCE = 1.05      # load up to this many times the limit is accepted
MIN_FAST_MM = 1.0     # shorter faster stretches take a neighbour's feed
FALL_MM = 3.0         # longest reduced stretch after a wall hit
MIN_CHIP_MM = 0.02    # feed per tooth below which the edge rubs
_SNAP_MM = 0.005      # feed changes this close to a vertex move onto it


@dataclass
class FeedSettings:
    """One step's Adaptive feed settings."""
    enabled: bool = False
    load_limit_pct: float = 75.0     # % of a full slot; 0 = no limit
    wall_feed_pct: float = 40.0      # % of the cutting feed; 100 = no change
    slowdown_mm: float = 2.0         # reduced feed before a wall hit


class FeedSchedule:
    """Feed factors along the moves of ToolPath.iter_indexed_moves.

    *spans* maps a move's number to (ends, factors): each factor holds up to
    the path length (mm from the move's start) in ends. Moves not in it run
    at full feed. *lengths* holds every move's length, 0 for rapids, to
    recognise the moves the schedule was built for."""

    def __init__(self, spans, lengths, min_feed, settings):
        self.spans = spans
        self.lengths = lengths
        self.min_feed = min_feed     # lowest reduced feed, mm/min; None without any
        self.settings = settings

    def describe(self):
        s = self.settings
        parts = []
        if s.load_limit_pct > 0.0:
            parts.append(f"load limit {s.load_limit_pct:g} % of a full slot")
        if s.wall_feed_pct < 100.0:
            parts.append(f"{s.wall_feed_pct:g} % feed from {s.slowdown_mm:g} mm "
                         f"before wall hits")
        parts.append("nothing to slow down" if self.min_feed is None
                     else f"lowest feed {self.min_feed:.0f} mm/min")
        return ", ".join(parts)

    def check_count(self, n):
        if n != len(self.lengths):
            raise ValueError("The feed schedule belongs to a different toolpath.")

    def apply(self, number, kind, pts):
        """(points, factors): move *number*'s points with one added wherever
        the feed changes inside an edge, and each edge's factor; factors is
        None at full feed."""
        if kind not in CL.KINDS or len(pts) < 2:
            return pts, None
        along = CL.arc_lengths(pts)
        if (number >= len(self.lengths)
                or abs(self.lengths[number] - along[-1]) > 1e-3):
            raise ValueError("The feed schedule belongs to a different toolpath.")
        if number not in self.spans:
            return pts, None
        ends, factors = self.spans[number]
        cuts = ends[:-1]
        at = np.clip(np.searchsorted(along, cuts), 1, len(along) - 1)
        near = np.where(cuts - along[at - 1] < along[at] - cuts, at - 1, at)
        snapped = np.abs(along[near] - cuts) <= _SNAP_MM
        cuts = np.where(snapped, along[near], cuts)
        out, s = [pts[0]], [0.0]
        new = [(c, e) for c, e, on in zip(cuts.tolist(), at.tolist(), snapped) if not on]
        k = 0
        for e in range(1, len(pts)):
            p0, p1 = pts[e - 1], pts[e]
            while k < len(new) and new[k][1] == e:
                c = new[k][0]
                t = (c - along[e - 1]) / (along[e] - along[e - 1])
                out.append(tuple(float(a + t * (b - a)) for a, b in zip(p0, p1)))
                s.append(c)
                k += 1
            out.append(p1)
            s.append(along[e])
        s = np.array(s)
        span = np.searchsorted(cuts, (s[1:] + s[:-1]) / 2, side='right')
        return out, factors[span].tolist()

    def vertex_factors(self, trace):
        """The factor at each vertex of *trace*, of the same moves."""
        out = np.ones(len(trace.load), dtype=np.float32)
        for number, first, last, s in _polylines(trace):
            if number in self.spans:
                ends, factors = self.spans[number]
                mid = (s[1:] + s[:-1]) / 2
                out[first + 1:last] = factors[
                    np.minimum(np.searchsorted(ends, mid), len(factors) - 1)]
                out[first] = out[first + 1]
        return out


def _polylines(trace):
    """(move number, first vertex, end vertex, path length at each vertex
    from the move's start) of every polyline of *trace*."""
    bounds = trace.move_vertex
    length = _polyline_lengths(trace)
    for i, number in enumerate(trace.move_index.tolist()):
        a, b = int(bounds[i]), int(bounds[i + 1])
        yield number, a, b, trace.move_start[i] + np.linspace(0.0, length[i], b - a)


def _polyline_lengths(trace):
    """A polyline ends where the move's next one starts, or with its move."""
    ends = trace.move_lengths[trace.move_index].copy()
    same = trace.move_index[1:] == trace.move_index[:-1]
    ends[:-1][same] = trace.move_start[1:][same]
    return ends - trace.move_start


def _load_factors(load_pct, limit_pct):
    ratio = limit_pct / np.maximum(load_pct.astype(np.float64), 1e-9)
    f = np.floor(np.minimum(ratio * TOLERANCE, 1.0) / STEP + 1e-6) * STEP
    return np.round(np.clip(f, STEP, 1.0), 6)


def _runs(values, group):
    """First index of each run of equal values within a group, and the end."""
    new = np.concatenate(([True], (values[1:] != values[:-1]) | (group[1:] != group[:-1])))
    return np.append(np.flatnonzero(new), len(values))


def _drop_short_fast(factor, ds, group):
    """Give stretches under MIN_FAST_MM that are faster than what surrounds
    them in their *group* the higher feed next to them."""
    while True:
        b = _runs(factor, group)
        a = b[:-1]
        v, g = factor[a], group[a]
        length = np.add.reduceat(ds, a)
        before = np.where(np.append(False, g[1:] == g[:-1]), np.append(0.0, v[:-1]), 0.0)
        after = np.where(np.append(g[1:] == g[:-1], False), np.append(v[1:], 0.0), 0.0)
        around = np.maximum(before, after)
        short = (length < MIN_FAST_MM - 1e-6) & (around > 0.0) & (around < v)
        if not short.any():
            return factor
        factor = np.repeat(np.where(short, around, v), np.diff(b))


def build(trace, settings, tool, step_down_mm, feed_rate, plunge_rate=0.0,
          ramp=None, accel_mm_s2=300.0):
    """The FeedSchedule for *trace*. *step_down_mm* is the load's reference
    (cutting_load.reference_step_down); feeds are in mm/min. A reduced feed
    is reached at *accel_mm_s2* before the place that needs it."""
    n = len(trace.load)
    ramp_pct = ramp.feed_pct if ramp is not None else 100.0
    # Vertex v stands for the edge that ends there, ds[v] long.
    ds = np.zeros(n)
    for i, length in enumerate(_polyline_lengths(trace)):
        a, b = trace.move_vertex[i], trace.move_vertex[i + 1]
        ds[a + 1:b] = length / (b - a - 1)
    s = np.cumsum(ds)
    first = np.repeat(trace.stretches[:-1], np.diff(trace.stretches))
    fed = trace.kind != CL.PLUNGE
    share = np.ones(n)       # of the cutting feed
    if settings.load_limit_pct > 0.0:
        # At the cutting feed, for ramps too.
        load = CL.load_percent(trace, tool, step_down_mm, feed_rate, plunge_rate)
        share = _load_factors(load, settings.load_limit_pct)

    def back(v, distance):
        """The first edge, within v's stretch, that reaches into the
        *distance* before the start of edge v."""
        goal = s[v] - ds[v] - distance
        return max(int(np.searchsorted(s, goal + 1e-6, side='right')), int(first[v]))

    if settings.wall_feed_pct < 100.0:
        low = settings.wall_feed_pct / 100.0
        for v in CL.contact_jumps(trace, tool, step_down_mm).tolist():
            stop = int(np.searchsorted(s, s[v] + FALL_MM + 1e-6, side='right'))
            end = trace.stretches[np.searchsorted(trace.stretches, v, side='right')]
            stop = min(stop, int(end))
            fallen = np.flatnonzero(trace.contact[v:stop] <= trace.contact[v] / 2.0)
            if len(fallen):
                stop = v + int(fallen[0])
            a = back(v, settings.slowdown_mm)
            share[a:stop] = np.minimum(share[a:stop], low)

    # ── Braking, and no short fast stretches ──────────────────────────────
    nominal = np.where(trace.kind == CL.RAMP, feed_rate * ramp_pct / 100.0, feed_rate)
    factor = np.where(fed, np.minimum(1.0, share * feed_rate / nominal), 1.0)
    speed = nominal * factor
    drops = np.flatnonzero((factor[1:] < 1.0) & (speed[1:] < speed[:-1])) + 1
    braked = factor.copy()
    for v in drops.tolist():
        if v == first[v]:
            continue
        distance = (nominal[v - 1] ** 2 - speed[v] ** 2) / 3600.0 / (2.0 * max(accel_mm_s2, 1e-6))
        a = back(v, max(distance, 0.0))
        need = np.maximum(np.floor(speed[v] / nominal[a:v] * 100.0 + 1e-6) / 100.0, 0.01)
        braked[a:v] = np.where(fed[a:v], np.minimum(braked[a:v], need), 1.0)
    kind_change = np.concatenate(([True], np.diff(trace.kind) != 0))
    kind_change[trace.stretches[:-1]] = True
    factor = _drop_short_fast(braked, ds, np.cumsum(kind_change))

    # ── Spans by move ─────────────────────────────────────────────────────
    parts = {}
    for number, a, b, along in _polylines(trace):
        ends, factors = parts.setdefault(number, ([], []))
        ends.append(along[1:])
        factors.append(factor[a + 1:b])
    spans = {}
    for number, (ends, factors) in parts.items():
        ends, factors = np.concatenate(ends), np.concatenate(factors)
        if factors.min() < 1.0:
            last = np.append(factors[1:] != factors[:-1], True)
            spans[number] = (ends[last], factors[last])
    slowed = (factor < 1.0) & fed
    min_feed = float((nominal * factor)[slowed].min()) if slowed.any() else None
    return FeedSchedule(spans, trace.move_lengths, min_feed, settings)


def chip_load_mm(feed, rpm, flutes):
    """Feed per tooth in mm at *feed* mm/min, or None without a speed."""
    return feed / (rpm * flutes) if rpm > 0 and flutes > 0 else None
