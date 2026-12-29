"""Cutting load along a computed toolpath (no Tk code).

simulate_load moves the tool along a ToolPath's feed moves over a height map
of the material and returns a LoadTrace with two values along the path:

- load: the material removed per mm of travel, a cross-section in mm². It
  equals the usual force proxy R * sum(a_p * cos(alpha) * d_alpha) over the
  engaged part of the circumference, so it grows with stepover, depth of cut
  and in corners.
- contact: the volume in mm³ that the tool, widened by a small deflection
  delta, would cut out of the material standing around it. The material just
  ahead is about to be cut and is no wall, so contact at a position is
  measured once the tool has moved on by look_ahead_mm, which clears the
  whole front of the widened tool on a straight path. What still stands is a
  wall at that moment, whether or not the step removes it later: a wall
  along the path gives a steady value, a dead end a short, high peak.

The material is one uint16 map (65535 codes over the deepest cut) on a grid
of its own, usually finer than the canvas since delta is small. Tool
positions are not rounded to its pixels.
"""
import math
from dataclasses import dataclass

import numpy as np

import tool_profile

USE_NUMBA = True          # the compiled kernel when numba is installed
_kernel = None            # compiled on first use; False once numba is found missing

FULL = 65535              # the deepest code of the material map
MAX_CELLS = 100_000_000   # grid pixels (2 bytes each); see plan_grid
MAX_RADIUS_PX = 150       # largest tool radius in grid pixels, for speed
MIN_RADIUS_PX = 15
MIN_DELTA_PX = 2.0        # narrower contact bands miss walls along the grid
# Pixel centres sit this far off the canvas pixels' grid lines, on which the
# walls of axis-aligned paths tend to lie.
_PIXEL_SHIFT = 0.25
RECORD_MM = 0.25          # path length per LoadTrace record
_CHUNK = 1 << 14          # samples per kernel call
_LUT = 4096               # entries of the profile table over the squared radius
_BAND_ROWS = 512

KINDS = ('cut', 'ramp', 'plunge', 'backoff')   # LoadTrace.kind codes
CUT, RAMP, PLUNGE, BACKOFF = range(4)


@dataclass
class Grid:
    """The material map's grid. Pixel (r, c) lies at stock position
    x0 + (c + 0.25) / px, y0 + (r + 0.25) / px (mm from the centre of the
    canvas's bottom-left pixel, y up)."""
    x0: float
    y0: float
    px: float           # pixels per mm
    shape: tuple        # (rows, columns)
    delta_mm: float     # the contact check's delta, at least MIN_DELTA_PX

    @property
    def nbytes(self):
        return 2 * self.shape[0] * self.shape[1]


@dataclass
class LoadTrace:
    """Load and contact along a path, one record per ~RECORD_MM.

    The records' ends are vertices of polylines, one per feed move; a move's
    first vertex is its start and repeats the values of its first record.
    """
    points: np.ndarray      # (N, 3) float32, toolpath x, y, z in mm
    load: np.ndarray        # (N,) float32, mm² (mm³ removed per mm of travel)
    contact: np.ndarray     # (N,) float32, mm³
    wall: np.ndarray        # (N,) float32, height in mm of the tallest wall touched
    kind: np.ndarray        # (N,) uint8, index into KINDS
    # Position along ToolPath.segments, counted in their points; a move
    # between segments has the point it leaves from or leads to.
    position: np.ndarray    # (N,) float32
    # First vertex of every stretch: moves that follow each other without a
    # rapid between them. Holds N as its last entry.
    stretches: np.ndarray
    # Where each polyline lies in the output of ToolPath.iter_indexed_moves:
    # the move's number there and the path length from that move's start to
    # the polyline's (a cut with vertical descents gives several). Its
    # records are evenly spaced; move_vertex is its first vertex and holds N
    # as its last entry.
    move_index: np.ndarray
    move_start: np.ndarray    # mm
    move_vertex: np.ndarray
    # Path length of every move iter_indexed_moves yields, 0 for rapids.
    move_lengths: np.ndarray
    max_depth_of_cut: float   # deepest material removed at one position, mm
    delta_mm: float           # the delta used, see Grid
    px_per_mm: float


# ── Tool profile ──────────────────────────────────────────────────────────

def _effective_radius(tool, deepest_mm):
    """The radius the tool can cut with down to *deepest_mm*."""
    R = tool.diameter_mm / 2.0
    if tool.profile == "V-Bit":
        cone = deepest_mm * math.tan(math.radians(tool.vbit_angle_deg / 2.0))
        return min(R, cone) if R > 0.0 else cone
    if tool.profile == "Custom":
        return tool_profile.curve_radius(tool.profile_curve)
    return R


def _height(tool, r):
    """Height of *tool*'s cutting edge above its tip at radius *r* (mm)."""
    r = np.asarray(r, dtype=np.float64)
    if tool.profile == "Ball":
        R = tool.diameter_mm / 2.0
        return R - np.sqrt(np.maximum(0.0, R * R - r * r))
    if tool.profile == "V-Bit":
        return r / math.tan(math.radians(tool.vbit_angle_deg / 2.0))
    if tool.profile == "Custom":
        return np.interp(r, *tool_profile.curve_arrays(tool.profile_curve))
    return np.zeros_like(r)


def full_slot_area(tool, depth_mm):
    """Cross-section (mm²) of a slot *depth_mm* deep cut by *tool*."""
    R = _effective_radius(tool, depth_mm)
    r = (np.arange(2000) + 0.5) * R / 2000
    return float(2.0 * R * np.mean(np.maximum(0.0, depth_mm - _height(tool, r))))


# ── Kernels ───────────────────────────────────────────────────────────────

def _numpy_visit(M, x, y, k, q, q_in, lut, remove):
    """(sum, maximum) in codes of what a tool with its tip at column *x*,
    row *y*, depth code *k* overlaps of the material *M*, between the radii
    *q_in* and *q* (pixels); *lut* is its _profile_table. Removes it when
    *remove*."""
    H, W = M.shape
    q2 = q * q
    r0, r1 = max(0, math.ceil(y - q)), min(H - 1, math.floor(y + q))
    c0, c1 = max(0, math.ceil(x - q)), min(W - 1, math.floor(x + q))
    if r1 < r0 or c1 < c0:
        return 0, 0
    d2 = ((np.arange(r0, r1 + 1) - y)[:, None] ** 2
          + (np.arange(c0, c1 + 1) - x) ** 2)
    inside = d2 <= q2
    if q_in > 0.0:
        inside &= d2 > q_in * q_in
    win = M[r0:r1 + 1, c0:c1 + 1]
    t = k - lut[(np.minimum(d2, q2) * ((len(lut) - 1) / q2)).astype(np.intp)]
    d = np.where(inside, t - win.astype(np.int64), 0)
    cut = d > 0
    if remove:
        win[cut] = t[cut]
    return int(d[cut].sum()), max(0, int(d.max()))


def _march(visit, M, xs, ys, ks, ahead, removed, q, lut, q_wide, q_in, lut_wide,
           volume, deepest, contact, wall):
    """Measure contact at the first len(ahead) positions, each after the
    material is removed up to and including position ahead[i]; *removed*
    positions are removed already. Fills volume/deepest for the positions
    removed and contact/wall for those measured (codes)."""
    for i in range(len(ahead)):
        while removed <= ahead[i]:
            volume[removed], deepest[removed] = visit(
                M, xs[removed], ys[removed], ks[removed], q, 0.0, lut, True)
            removed += 1
        contact[i], wall[i] = visit(M, xs[i], ys[i], ks[i], q_wide, q_in, lut_wide, False)


def _get_kernel():
    global _kernel
    if _kernel is None:
        try:
            import numba
        except ImportError:
            _kernel = False
            return _kernel

        @numba.njit(cache=True)
        def _visit(M, x, y, k, q, q_in, lut, remove):
            # _numpy_visit, row by row.
            H, W = M.shape
            q2 = q * q
            scale = (len(lut) - 1) / q2
            acc = np.int64(0)
            top = np.int64(0)
            for r in range(max(0, int(math.ceil(y - q))),
                           min(H - 1, int(math.floor(y + q))) + 1):
                dy2 = (r - y) ** 2
                if dy2 > q2:
                    continue
                hw = math.sqrt(q2 - dy2)
                c1 = min(W - 1, int(math.floor(x + hw)))
                # The columns skip0..skip1 lie inside radius q_in.
                skip0, skip1 = c1 + 1, c1
                if dy2 < q_in * q_in:
                    hi = math.sqrt(q_in * q_in - dy2)
                    skip0 = int(math.ceil(x - hi))
                    skip1 = int(math.floor(x + hi))
                c = max(0, int(math.ceil(x - hw)))
                while c <= c1:
                    if skip0 <= c <= skip1:
                        c = skip1 + 1
                        continue
                    t = k - lut[int((dy2 + (c - x) ** 2) * scale)]
                    d = t - np.int64(M[r, c])
                    if d > 0:
                        acc += d
                        if d > top:
                            top = d
                        if remove:
                            M[r, c] = np.uint16(t)
                    c += 1
            return acc, top

        _kernel = (numba.njit(cache=True)(_march), _visit)
    return _kernel


def _run_kernel(*args):
    kern = _get_kernel() if USE_NUMBA else False
    if not kern:
        _march(_numpy_visit, *args)
        return
    from grey_morphology import _numba_lock
    march, visit = kern
    with _numba_lock:
        march(visit, *args)


# ── Path ──────────────────────────────────────────────────────────────────

def arc_lengths(pts):
    """Path length (mm) from the first of *pts* to each of them."""
    d = np.diff(np.asarray(pts, dtype=np.float64), axis=0)
    return np.concatenate(([0.0], np.cumsum(np.linalg.norm(d, axis=1))))


def _split_descents(pts):
    """Split the points of a cut into (kind, first, last) runs of vertices:
    vertical descents run at the plunge rate, so they count as plunges."""
    d = np.diff(pts, axis=0)
    down = (np.abs(d[:, 0]) < 1e-6) & (np.abs(d[:, 1]) < 1e-6) & (d[:, 2] < -1e-9)
    if not down.any():
        return [(CUT, 0, len(pts) - 1)]
    cuts = np.flatnonzero(np.diff(down)) + 1
    bounds = [0, *cuts.tolist(), len(down)]
    return [(PLUNGE if down[a] else CUT, a, b) for a, b in zip(bounds, bounds[1:])]


class _Path:
    """The feed moves of a toolpath as arrays: vertices, edges and records."""

    def __init__(self, toolpath, z_safe, ramp, backoff, arc):
        first = np.concatenate(([0], np.cumsum([len(s) for s in toolpath.segments])))
        verts, positions, kinds, new_stretch = [], [], [], []
        move_index, move_start, move_lengths = [], [], []
        end = None
        for number, (i, kind, pts) in enumerate(toolpath.iter_indexed_moves(
                z_safe=z_safe, ramp=ramp, backoff=backoff, arc=arc)):
            if kind not in KINDS or len(pts) < 2:
                move_lengths.append(0.0)
                end = None
                continue
            pts = np.asarray(pts, dtype=np.float64)
            along = arc_lengths(pts)
            move_lengths.append(along[-1])
            if kind == 'cut':
                pos = np.arange(first[i], first[i] + len(pts), dtype=np.float64)
                parts = _split_descents(pts)
            else:
                at = first[i + 1] - 1 if kind == 'backoff' else first[i]
                pos = np.full(len(pts), float(at))
                parts = [(KINDS.index(kind), 0, len(pts) - 1)]
            for code, a, b in parts:
                v = pts[a:b + 1]
                if not np.any(v != v[0]):
                    continue
                verts.append(v)
                positions.append(pos[a:b + 1])
                kinds.append(code)
                move_index.append(number)
                move_start.append(along[a])
                new_stretch.append(end is None or not np.allclose(end, v[0], atol=1e-3))
                end = v[-1]
        self.n_moves = len(verts)
        if not self.n_moves:
            return
        n_verts = np.array([len(v) for v in verts])
        V = np.concatenate(verts)
        pos = np.concatenate(positions)
        self.kinds = np.array(kinds, dtype=np.uint8)
        self.move_index = np.array(move_index)
        self.move_start = np.array(move_start)
        self.move_lengths = np.array(move_lengths)
        self.new_stretch = np.array(new_stretch)
        move = np.repeat(np.arange(self.n_moves), n_verts)
        self.starts = V[np.concatenate(([0], np.cumsum(n_verts)[:-1]))]
        self.start_pos = pos[np.concatenate(([0], np.cumsum(n_verts)[:-1]))]
        d = np.diff(V, axis=0)
        length = np.linalg.norm(d, axis=1)
        keep = (move[1:] == move[:-1]) & (length > 1e-9)
        self.p0, self.d, self.length = V[:-1][keep], d[keep], length[keep]
        self.move = move[:-1][keep]
        self.pos0, self.dpos = pos[:-1][keep], np.diff(pos)[keep]
        self.min, self.max = V.min(axis=0), V.max(axis=0)
        # Arc length of each edge's start within its move, and the records.
        cum = np.concatenate(([0.0], np.cumsum(self.length)))
        firsts = np.searchsorted(self.move, np.arange(self.n_moves))
        self.arc0 = cum[:-1] - cum[firsts][self.move]
        self.move_len = np.bincount(self.move, self.length, minlength=self.n_moves)
        self.n_rec = np.maximum(1, np.rint(self.move_len / RECORD_MM)).astype(np.int64)
        self.rec0 = np.concatenate(([0], np.cumsum(self.n_rec)))

        # Arc length along all moves at which each move's stretch ends.
        ends = np.cumsum(self.move_len)
        last = np.append(np.flatnonzero(self.new_stretch)[1:], self.n_moves) - 1
        self.cum = cum
        self.stretch_end = ends[last][np.cumsum(self.new_stretch) - 1]

    def set_spacing(self, px):
        """Place a sample at the end of every 1/px mm step (or shorter) of
        each edge; returns their number."""
        self.n_samp = np.maximum(1, np.ceil(self.length * px - 1e-6)).astype(np.int64)
        self.samp0 = np.concatenate(([0], np.cumsum(self.n_samp)))
        return int(self.samp0[-1])

    def samples(self, a, b):
        """(points, position, record) of the samples a..b-1."""
        s = np.arange(a, b)
        e = np.searchsorted(self.samp0, s, side='right') - 1
        j = s - self.samp0[e]
        t = (j + 1) / self.n_samp[e]
        m = self.move[e]
        mid = self.arc0[e] + (j + 0.5) / self.n_samp[e] * self.length[e]
        rec = np.minimum((mid / self.move_len[m] * self.n_rec[m]).astype(np.int64),
                         self.n_rec[m] - 1)
        return (self.p0[e] + t[:, None] * self.d[e], self.pos0[e] + t * self.dpos[e],
                self.rec0[m] + rec)

    def ahead(self, a, b, distance):
        """For the samples a..b-1, the last sample at most *distance* mm
        further along the path, within the same stretch."""
        s = np.arange(a, b)
        e = np.searchsorted(self.samp0, s, side='right') - 1
        arc = self.cum[e] + (s - self.samp0[e] + 1) / self.n_samp[e] * self.length[e]
        goal = np.minimum(arc + distance, self.stretch_end[self.move[e]]) + 1e-6
        f = np.minimum(np.searchsorted(self.cum, goal, side='right') - 1,
                       len(self.length) - 1)
        n = np.floor((goal - self.cum[f]) / self.length[f] * self.n_samp[f]).astype(np.int64)
        return np.maximum(self.samp0[f] + np.minimum(n, self.n_samp[f]) - 1, s)


# ── Simulation ────────────────────────────────────────────────────────────

def plan_grid(lo, hi, radius_mm, delta_mm, canvas_shape, canvas_px):
    """The Grid for a path spanning stock positions *lo* to *hi* (x, y in
    mm): a whole multiple of the canvas density that gives the tool radius
    MIN_RADIUS_PX and delta MIN_DELTA_PX pixels, unless that exceeds
    MAX_CELLS or MAX_RADIUS_PX; delta is then raised to MIN_DELTA_PX. Covers
    the path plus the widened tool, within the stock."""
    density = max(canvas_px)
    target = max(MIN_RADIUS_PX / max(radius_mm, 1e-6), MIN_DELTA_PX / delta_mm)

    def grid(k):
        px = density * k
        delta = max(delta_mm, MIN_DELTA_PX / px)
        reach = radius_mm + delta + 1.0 / px
        origin, size = [], []
        for axis in (0, 1):
            step = 1.0 / canvas_px[axis]
            n = canvas_shape[1 - axis]
            a = max(lo[axis] - reach, -0.5 * step)
            b = min(hi[axis] + reach, (n - 0.5) * step)
            # Aligned with the canvas pixels, so that _PIXEL_SHIFT holds.
            a = (math.floor(a / step + 0.5) - 0.5) * step
            origin.append(a)
            size.append(max(1, int(round((b - a) * px))))
        return Grid(origin[0], origin[1], px, (size[1], size[0]), delta)

    k = max(1, math.ceil(target / density - 1e-9))
    while k > 1:
        g = grid(k)
        if (g.shape[0] * g.shape[1] <= MAX_CELLS
                and radius_mm * g.px <= MAX_RADIUS_PX):
            return g
        k -= 1
    return grid(1)


def _initial_material(grid, prior_codes, prior_alpha, canvas_shape, canvas_px,
                      depth_scale):
    """The uint16 material map at the step's start: *prior_codes* (the
    previous step's result as unit_map codes, None for uncut stock) times
    *depth_scale*, the nearest canvas pixel for each grid pixel. Where
    *prior_alpha* is below half, the stock is cut through."""
    M = np.zeros(grid.shape, dtype=np.uint16)
    if prior_codes is None:
        return M
    H, W = grid.shape
    h, w = prior_codes.shape

    def nearest(n, origin, density, count):
        at = origin + (np.arange(n) + _PIXEL_SHIFT) / grid.px
        return np.clip(np.rint(at * density).astype(np.intp), 0, count - 1)

    cols = nearest(W, grid.x0, canvas_px[0] * w / canvas_shape[1], w)
    rows = h - 1 - nearest(H, grid.y0, canvas_px[1] * h / canvas_shape[0], h)
    for r0 in range(0, H, _BAND_ROWS):
        rr = rows[r0:r0 + _BAND_ROWS]
        band = prior_codes[rr[:, None], cols].astype(np.float32) * np.float32(depth_scale)
        M[r0:r0 + _BAND_ROWS] = np.rint(np.minimum(band, FULL))
        if prior_alpha is not None:
            holes = prior_alpha[rr[:, None], cols] < (np.iinfo(prior_alpha.dtype).max // 2)
            M[r0:r0 + _BAND_ROWS][holes] = FULL
    return M


def look_ahead_mm(radius_mm, delta_mm):
    """How far a tool has to move straight on until it has cleared all of
    the band between its radius and radius + delta that lies ahead of it;
    only the parts beyond its sides then remain."""
    return math.sqrt((radius_mm + delta_mm) ** 2 - radius_mm ** 2)


def _profile_table(tool, radius_mm, widen_mm, codes_per_mm):
    """The profile's height in codes over the squared radius, from 0 to
    (radius + widen)²: every point of the edge moved out by *widen_mm*."""
    q = radius_mm + widen_mm
    r = q * np.sqrt(np.arange(_LUT + 1) / _LUT)
    h = _height(tool, np.clip(r - widen_mm, 0.0, radius_mm))
    return np.rint(h * codes_per_mm).astype(np.int64)


def _smooth(volume, length, group, half):
    """volume / length averaged over *half* records either side, within
    runs of equal *group*."""
    n = len(volume)
    edges = np.flatnonzero(np.diff(group)) + 1
    starts = np.concatenate(([0], edges))
    ends = np.concatenate((edges, [n]))
    run = np.repeat(np.arange(len(starts)), ends - starts)
    i = np.arange(n)
    a = np.maximum(i - half, starts[run])
    b = np.minimum(i + half + 1, ends[run])
    cv = np.concatenate(([0.0], np.cumsum(volume)))
    cl = np.concatenate(([0.0], np.cumsum(length)))
    return (cv[b] - cv[a]) / np.maximum(cl[b] - cl[a], 1e-12)


def simulate_load(toolpath, tool, stock_mm, origin, max_depth_mm,
                  prior_codes=None, prior_alpha=None, delta_mm=0.1, z_safe=5.0,
                  ramp=None, backoff=None, arc=None, progress=None,
                  make_room=None):
    """The LoadTrace of *toolpath* cut with *tool*, or None when it has no
    feed moves.

    *stock_mm* is the stock's (width, height), *origin* the G-code origin
    and *max_depth_mm* the depth the result maps are normalised to, all as
    the step was computed with; the canvas grid is that of its own result.
    *prior_codes* and *prior_alpha* are the previous step's result_u16 and
    alpha_u16. *ramp*, *backoff* and *arc* are the dressup settings that
    G-code is written with. *progress(pct, msg)* may raise to cancel;
    *make_room(nbytes)* is called before the map is allocated.
    """
    progress = progress or (lambda pct, msg="": None)
    progress(0, "Collecting feed moves…")
    path = _Path(toolpath, z_safe, ramp, backoff, arc)
    if not path.n_moves:
        return None

    canvas_shape = toolpath.result_u16.shape
    h, w = canvas_shape
    canvas_px = (w / stock_mm[0], h / stock_mm[1])
    W_mm, H_mm = (w - 1) / canvas_px[0], (h - 1) / canvas_px[1]
    ox = {"Bottom-Right": W_mm, "Top-Right": W_mm, "Center": W_mm / 2}.get(origin, 0.0)
    oy = {"Top-Left": H_mm, "Top-Right": H_mm, "Center": H_mm / 2}.get(origin, 0.0)

    deepest_mm = max(max_depth_mm, -float(path.min[2]), 1e-6)
    codes_per_mm = FULL / deepest_mm
    R = _effective_radius(tool, deepest_mm)
    grid = plan_grid((path.min[0] + ox, path.min[1] + oy),
                     (path.max[0] + ox, path.max[1] + oy),
                     R, delta_mm, canvas_shape, canvas_px)
    if make_room is not None:
        make_room(grid.nbytes)
    progress(2, f"Material model: {grid.shape[1]} × {grid.shape[0]} px at "
                f"{grid.px:.3g} px/mm")
    M = _initial_material(grid, prior_codes, prior_alpha, canvas_shape, canvas_px,
                          max_depth_mm / deepest_mm)

    n_rec = int(path.rec0[-1])
    volume = np.zeros(n_rec)
    contact = np.zeros(n_rec, dtype=np.float32)
    wall = np.zeros(n_rec, dtype=np.float32)
    ends = np.zeros((n_rec, 3), dtype=np.float32)
    end_pos = np.zeros(n_rec, dtype=np.float32)
    per_code = 1.0 / (codes_per_mm * grid.px ** 2)      # mm³ per code and pixel
    deepest_cut = 0
    n_samples = path.set_spacing(grid.px)
    distance = look_ahead_mm(R, grid.delta_mm) + 1.0 / grid.px
    lut = _profile_table(tool, R, 0.0, codes_per_mm)
    lut_wide = _profile_table(tool, R, grid.delta_mm, codes_per_mm)
    # A flat tool leaves nothing inside its own radius, so its contact is
    # all in the band around it.
    q_in = R * grid.px if tool.profile == "End Mill" else 0.0

    def groups(rec):
        """(record, first sample) of each run of equal *rec*."""
        starts = np.concatenate(([0], np.flatnonzero(np.diff(rec)) + 1))
        return rec[starts], starts

    progress(5, "Moving the tool along the path…")
    removed = 0
    for a in range(0, n_samples, _CHUNK):
        b = min(a + _CHUNK, n_samples)
        ahead = path.ahead(a, b, distance)
        stop = int(ahead[-1]) + 1
        pts, pos, rec = path.samples(a, stop)
        vol, deep = np.zeros((2, stop - a), dtype=np.int64)
        con, tall = np.empty((2, b - a), dtype=np.int64)
        _run_kernel(M, (pts[:, 0] + ox - grid.x0) * grid.px - _PIXEL_SHIFT,
                    (pts[:, 1] + oy - grid.y0) * grid.px - _PIXEL_SHIFT,
                    np.rint(-pts[:, 2] * codes_per_mm).astype(np.int64),
                    ahead - a, removed - a, R * grid.px, lut,
                    (R + grid.delta_mm) * grid.px, q_in, lut_wide,
                    vol, deep, con, tall)
        # Positions removed for an earlier chunk have volume 0 here.
        at, starts = groups(rec)
        volume[at] += np.add.reduceat(vol, starts) * per_code
        deepest_cut = max(deepest_cut, int(deep.max()))
        removed = stop
        at, starts = groups(rec[:b - a])
        contact[at] = np.maximum(contact[at],
                                 np.maximum.reduceat(con, starts) * per_code)
        wall[at] = np.maximum(wall[at],
                              np.maximum.reduceat(tall, starts) / codes_per_mm)
        last = np.concatenate((starts[1:], [b - a])) - 1
        ends[at], end_pos[at] = pts[last], pos[last]
        progress(5 + 90 * b / n_samples, "")
    del M

    # ── Smoothing, over runs of one kind without a rapid between ──────────
    rec_move = np.repeat(np.arange(path.n_moves), path.n_rec)
    rec_len = (path.move_len / path.n_rec)[rec_move]
    kind_change = np.concatenate(([True], np.diff(path.kinds) != 0))
    group = np.cumsum(kind_change | path.new_stretch)[rec_move]
    window = max(R / 3.0, 5.0 / grid.px)
    load = _smooth(volume, rec_len, group, int(round(window / RECORD_MM)) // 2)

    # ── Vertices: every move's start, then its records' ends ──────────────
    first = path.rec0[:-1]
    vert0 = first + np.arange(path.n_moves)
    trace = LoadTrace(
        points=np.insert(ends, first, path.starts, axis=0),
        load=np.insert(load, first, load[first]).astype(np.float32),
        contact=np.insert(contact, first, contact[first]),
        wall=np.insert(wall, first, wall[first]),
        kind=np.repeat(path.kinds, path.n_rec + 1),
        position=np.insert(end_pos, first, path.start_pos),
        stretches=np.append(vert0[path.new_stretch], n_rec + path.n_moves),
        move_index=path.move_index, move_start=path.move_start,
        move_vertex=np.append(vert0, n_rec + path.n_moves),
        move_lengths=path.move_lengths,
        max_depth_of_cut=deepest_cut / codes_per_mm,
        delta_mm=grid.delta_mm, px_per_mm=grid.px)
    progress(100, "Cutting load simulated.")
    return trace


# ── Evaluation ────────────────────────────────────────────────────────────

def reference_step_down(metadata, max_depth_of_cut):
    """The step-down that 100 % load refers to: the step's own, Level
    Clearing's largest level spacing, or else the deepest cut found."""
    step_down = float(metadata.get('stepdown_mm') or 0.0)
    if step_down <= 0.0 and metadata.get('levels_mm'):
        step_down = float(np.max(np.diff([0.0, *metadata['levels_mm']])))
    return step_down if step_down > 0.0 else max_depth_of_cut


def load_percent(trace, tool, step_down_mm, feed_rate=1.0, plunge_rate=0.0,
                 ramp_feed_pct=100.0):
    """*trace*'s load as % of a full slot *step_down_mm* deep at the cutting
    feed; ramps and plunges count in proportion to their own feed."""
    area = full_slot_area(tool, step_down_mm) if step_down_mm > 0.0 else 0.0
    if area <= 0.0:
        return np.zeros_like(trace.load)
    factor = np.ones(len(KINDS), dtype=np.float32)
    factor[RAMP] = ramp_feed_pct / 100.0
    if plunge_rate > 0.0 and feed_rate > 0.0:
        factor[PLUNGE] = plunge_rate / feed_rate
    return trace.load * factor[trace.kind] * np.float32(100.0 / area)


def colour_runs(trace, values, vmax, n_bins=16, visible=None, max_runs=20000):
    """Polylines of one colour each: a list of (M, 3) arrays and an array
    with each one's value, the middle of its of *n_bins* bins over 0..vmax.

    Every record takes the highest value within one record of it, so that
    short peaks stay visible and short dips don't split a line; the reach
    grows while there are more than *max_runs* lines. *visible* masks
    vertices to draw. Points on a straight line are left out.
    """
    from scipy.ndimage import maximum_filter1d
    n = len(values)
    # Edge i joins vertices i and i + 1 and has the value of vertex i + 1.
    joined = np.ones(max(n - 1, 0), dtype=bool)
    joined[trace.stretches[1:-1] - 1] = False
    edge = joined.copy()
    if visible is not None:
        edge &= visible[:-1] & visible[1:]
    if not edge.any():
        return [], np.zeros(0)
    # Stretches are kept apart by a gap of zeros as wide as the filter.
    stretch = np.concatenate(([0], np.cumsum(~joined)))
    bins = np.clip((values / max(vmax, 1e-12) * n_bins).astype(np.int64), 0, n_bins - 1)
    reach = 1
    while True:
        padded = np.zeros(n + reach * (int(stretch[-1]) + 1), dtype=np.int64)
        at = np.arange(n) + reach * stretch
        padded[at] = bins
        b = maximum_filter1d(padded, 2 * reach + 1)[at][1:]
        begins = edge & np.concatenate(([True], ~edge[:-1] | (b[1:] != b[:-1])))
        if np.count_nonzero(begins) <= max_runs or reach >= 64:
            break
        reach *= 2
    first = np.flatnonzero(begins)
    finishes = edge & np.concatenate((~edge[1:] | begins[1:], [True]))
    last = np.flatnonzero(finishes) + 1
    # A vertex is needed at a run's ends and where the direction changes.
    pts = trace.points.astype(np.float64)
    d = np.diff(pts, axis=0)
    length = np.linalg.norm(d, axis=1, keepdims=True)
    d = np.divide(d, length, out=np.zeros_like(d), where=length > 1e-9)
    keep = np.ones(n, dtype=bool)
    keep[1:-1] = np.einsum('ij,ij->i', d[1:], d[:-1]) < 1.0 - 1e-6
    lines = []
    for a, z in zip(first.tolist(), last.tolist()):
        k = keep[a:z + 1].copy()
        k[0] = k[-1] = True
        lines.append(trace.points[a:z + 1][k])
    return lines, (b[first] + 0.5) * vmax / n_bins


def wall_contact_volume(tool, height_mm, delta_mm):
    """Contact (mm³) of a tool of *tool*'s diameter running along a straight
    vertical wall *height_mm* high: a circle's segment times the height."""
    R = tool.diameter_mm / 2.0
    outer = R + delta_mm
    return height_mm * (outer * outer * math.acos(R / outer)
                        - R * math.sqrt(outer * outer - R * R))


def contact_jumps(trace, tool, step_down_mm, walls=3.0, factor=2.0, rise_mm=1.0,
                  fall_mm=3.0):
    """Vertices where a cut runs into a wall, such as the end of a slot: the
    contact is at least *walls* times that of a straight wall as high as the
    one touched (the end of a slot or an inside corner reaches 4 and more,
    the ripple along a wall followed by short straight moves about 2), at
    least that of a straight wall *step_down_mm* high, and *factor* times its lowest value over the
    *rise_mm* before, and either falls back by *factor* within *fall_mm* or
    the cut ends within *rise_mm*. The highest vertex within *rise_mm* is
    taken. Contact that rises and stays, as where a path joins a wall, is no
    jump."""
    v, n = trace.contact, len(trace.contact)
    straight = wall_contact_volume(tool, 1.0, trace.delta_mm)
    floor = straight * np.maximum(step_down_mm, walls * trace.wall)
    cand = np.flatnonzero((trace.kind == CUT) & (v >= floor))
    if not len(cand):
        return cand
    # Runs of one kind without a rapid between; windows stay inside them.
    new_run = np.concatenate(([True], np.diff(trace.kind) != 0))
    new_run[trace.stretches[:-1]] = True
    starts = np.flatnonzero(new_run)
    run = np.cumsum(new_run)[cand] - 1
    first, end = starts[run], np.append(starts[1:], n)[run]
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(
        np.diff(trace.points.astype(np.float64), axis=0), axis=1))))

    def window(before, after):
        return (np.maximum(np.searchsorted(s, s[cand] - before - 1e-6), first),
                np.minimum(np.searchsorted(s, s[cand] + after + 1e-6), end))

    def over(ufunc, a, b):
        # reduceat over the pairs (a, b), whose odd results are the gaps.
        return ufunc.reduceat(np.append(v, v[-1]), np.stack([a, b], 1).ravel())[::2]

    limit = v[cand] / factor
    a, b = window(rise_mm, rise_mm)
    rises = over(np.minimum, a, cand + 1) <= limit
    falls = over(np.minimum, cand, window(0.0, fall_mm)[1]) <= limit
    ends = s[end - 1] - s[cand] <= rise_mm + 1e-6
    top = v[cand] >= over(np.maximum, a, b)
    jumps = cand[rises & (falls | ends) & top]
    # Equal neighbours count once.
    return jumps[np.concatenate(([True], np.diff(s[jumps]) > rise_mm))[:len(jumps)]]
