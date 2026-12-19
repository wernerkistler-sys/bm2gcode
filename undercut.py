"""Undercut toolpaths: waterline roughing and finishing under overhangs.

A cutter whose head is wider than its neck (Lollipop, T-Slot, Dovetail) can
reach sideways under an overhang that a vertical plunge never reaches. This
module plans such cuts from the undercut gaps of the step's STL sources
(layers.Gaps) at uniform depth levels. At each level it finds where the
whole tool fits between the floor below and the ceiling above, cuts rings
that start in open sky and work toward the undercut wall, ends with the
waterline along the wall, and joins each chain of rings to open sky with
lead paths at the level's depth, so that every plunge and retract happens
where nothing is overhead. See README.md's "Undercut" section.

Depths are normalised as in algorithms.py: 0 = stock top, 1 = max_depth,
larger = deeper.
"""
import math

import numpy as np

from tool import Tool, UNDERCUT_PROFILES, undercut_geometry_error
from toolpath import ToolPath
import unit_map

SKY  = -2.0e6   # ceiling of a column with nothing overhead
NECK = 1.0e6    # tool top over the neck: the neck runs up without end
MAX_BANDS = 8   # underside-height bands a footprint is split into at most
TOP_EPS = 1e-6  # a gap ceiling this close to the top surface opens to the sky
OPEN_BOTTOM_TOL = 1e-4  # a gap floor this close to full depth is open below
# Least distance (px) between a path back and the wall just cut: a traced
# contour and its simplification each lie within about a pixel of the ring.
RETRACE_CLEARANCE_PX = 2.0
ROOM_SKY = 1.0e6  # room of a clear-sky point: nothing there is left to cut
# Share of a blocked pixel's plunge collision a gap must take away for the
# waterline beside it to count as undercut (see the ring stretches).
GAP_GAIN_MIN = 0.5


def equivalent_2p5d_tool(tool):
    """The 2.5D tool with the same underside: what a vertical plunge sees."""
    if tool.profile == "Lollipop":
        return Tool("Ball", tool.diameter_mm)
    return Tool("End Mill", tool.diameter_mm)


def _head_profile(tool, r):
    """(lo, hi) in mm of the head at radii *r* (0 <= r <= R): the heights
    of its underside and top above the tip, ignoring the neck."""
    R = tool.diameter_mm / 2.0
    if tool.profile == "Lollipop":
        half = np.sqrt(np.maximum(0.0, R * R - r * r))
        return R - half, R + half
    if tool.profile == "T-Slot":
        return np.zeros_like(r), np.full_like(r, tool.head_height_mm)
    if tool.profile == "Dovetail":
        tan_a = math.tan(math.radians(tool.dovetail_angle_deg))
        return (np.zeros_like(r),
                np.clip((R - r) * tan_a, 0.0, tool.head_height_mm))
    raise ValueError(f"Not an undercut profile: {tool.profile!r}")


def build_undercut_kernels(tool, px_per_mm, max_depth, allowance_mm=0.0):
    """Return (lo, hi, footprint) for an undercut tool, normalised by
    max_depth and centred on the tool axis.

    The tool fills depths [d - hi, d - lo] in each column of its footprint
    when its tip is at depth d: lo is the underside's height above the tip,
    hi the top's. Over the neck hi is NECK. A positive *allowance_mm* grows
    the tool by a sphere of that radius (the exact Minkowski sum), so the
    real tool stays that far from the surface while the tip reference is
    unchanged. Because the tool is rotationally symmetric, the point of it
    nearest any point lies in that point's meridian plane, so the sum is
    taken on the (r, height) profile: lo'(r) = min lo(r') - sqrt(a^2 -
    (r - r')^2) over |r - r'| <= a, and hi' likewise with max and +.
    """
    R = tool.diameter_mm / 2.0
    r_n = tool.neck_diameter_mm / 2.0
    a = max(allowance_mm, 0.0)
    k_rad = max(1, int(np.ceil((R + a) * px_per_mm)))
    ky, kx = np.mgrid[-k_rad:k_rad + 1, -k_rad:k_rad + 1]
    r_px = np.sqrt(kx ** 2 + ky ** 2)
    footprint = r_px <= k_rad
    # Pixels between R + a and the footprint's edge take the rim's values,
    # so the discretised tool is never smaller than the real one.
    r_eff = np.minimum(r_px / px_per_mm, R + a)
    radii, inv = np.unique(r_eff, return_inverse=True)

    if a > 0.0:
        rp = np.linspace(0.0, R, max(400, int(np.ceil(R / (a / 100.0))) + 1))
        lo_p, hi_p = _head_profile(tool, rp)
        dr = radii[:, None] - rp[None, :]
        reach = np.abs(dr) <= a
        cap = np.sqrt(np.maximum(0.0, a * a - dr * dr))
        lo_r = np.min(np.where(reach, lo_p[None, :] - cap, np.inf), axis=1)
        hi_r = np.max(np.where(reach, hi_p[None, :] + cap, -np.inf), axis=1)
    else:
        lo_r, hi_r = _head_profile(tool, radii)

    lo = (lo_r / max_depth)[inv].reshape(r_px.shape)
    hi = (hi_r / max_depth)[inv].reshape(r_px.shape)
    # Half a pixel wider than the (grown) neck, so the discretised neck is
    # never thinner than the real one.
    hi[r_px / px_per_mm <= r_n + a + 0.5 / px_per_mm] = NECK
    lo = np.where(footprint, lo, 0.0)
    hi = np.where(footprint, hi, 0.0)
    return lo.astype(np.float64), hi.astype(np.float64), footprint


def _shank_limit(depth_map, tool, px_per_mm, max_depth, allowance_mm):
    """Deepest tip depth at which a shank wider than the neck stays above
    all material: the shank starts neck_length_mm above the tip, and its
    columns must be clear from there up. None if there is no wider shank."""
    if tool.shank_diameter_mm <= tool.neck_diameter_mm:
        return None
    from grey_morphology import grey_erosion
    r_s = tool.shank_diameter_mm / 2.0 + allowance_mm
    k = max(1, int(np.ceil(r_s * px_per_mm)))
    ky, kx = np.mgrid[-k:k + 1, -k:k + 1]
    fp = np.sqrt(kx ** 2 + ky ** 2) <= r_s * px_per_mm + 0.5
    top = grey_erosion(depth_map.astype(np.float32, copy=False), footprint=fp)
    return top + (tool.neck_length_mm - allowance_mm) / max_depth


def _lo_bands(lo, footprint, step):
    """Split *footprint* into bands whose underside heights lo span at most
    *step*: [(lo_mid, band footprint)], lo_mid the middle of the band's lo
    range. A flat underside (T-Slot, Dovetail) is one band."""
    vals = lo[footprint]
    lo_min = float(vals.min())
    n = max(1, int(np.ceil((float(vals.max()) - lo_min) / step)))
    idx = np.minimum(((lo - lo_min) / step).astype(np.int64), n - 1)
    bands = []
    for j in range(n):
        band = footprint & (idx == j)
        if band.any():
            v = lo[band]
            bands.append((0.5 * (float(v.min()) + float(v.max())), band))
    return bands


def _floor_ceil_at(gaps, gap_pix, top, d):
    """Per-column floor and ceiling bounding the air at depth d (the
    tool's underside in that column): the deepest gap starting above d
    (the solid containing d, or the air just above it, lies below that
    gap's ceiling). Columns with no such gap have the top surface as floor
    and open sky above. Returns (F, C, active) with active marking the
    columns that use a gap."""
    F, C, active = _GapPicker(gaps, gap_pix, top).advance(d)
    return F.copy(), C.copy(), active.copy()


class _GapPicker:
    """_floor_ceil_at for a depth that rises from call to call: advance(d)
    writes only the gaps whose ceiling d has passed since the last call,
    into F, C and active arrays it keeps and returns. F and C are float32:
    one picker per band holds a pair, and float32's rounding (below 1e-7
    near full depth) stays far inside the half grey level the free space
    is tested against."""

    def __init__(self, gaps, gap_pix, top, order=None, ceil_sorted=None):
        """*order* (gaps by ceiling; equal ceilings in column order) and
        *ceil_sorted* (gaps.ceil[order]) are computed when not given; the
        pickers of one step share them, and *top*, which is only read."""
        self.gaps, self.gap_pix, self.top = gaps, gap_pix, top
        self.order = np.argsort(gaps.ceil, kind="stable") if order is None else order
        self.ceil_sorted = gaps.ceil[self.order] if ceil_sorted is None else ceil_sorted
        self._reset()

    def _reset(self):
        self.F = self.top.astype(np.float32)
        self.C = np.full(self.top.shape, SKY, np.float32)
        self.active = np.zeros(self.top.shape, bool)
        self.n = 0          # gaps written: order[:n], those with ceil < d
        self.d = -np.inf

    def advance(self, d):
        if d < self.d:
            self._reset()
        self.d = d
        n = int(np.searchsorted(self.ceil_sorted, d, side="left"))
        if n > self.n:
            # A column's gaps are shallowest first and any gap passed
            # earlier has a lower ceiling, so the column's last new gap is
            # the deepest one above d.
            idx = np.sort(self.order[self.n:n])
            pix = self.gap_pix[idx]
            last = idx[np.r_[pix[1:] != pix[:-1], True]]
            self.F.flat[self.gap_pix[last]] = self.gaps.floor[last]
            self.C.flat[self.gap_pix[last]] = self.gaps.ceil[last]
            self.active.flat[self.gap_pix[last]] = True
            self.n = n
        return self.F, self.C, self.active


def _open_to_sky(depth_map, gaps):
    """(depth_map, gaps) with every gap that starts at its column's top
    surface (within TOP_EPS) merged into the open sky above it: no solid
    lies between, so the column's top drops to the gap's floor and the gap
    is dropped -- repeatedly, down a column. Such gaps are where the
    composite's top is not solid: a partly covered outline pixel, whose top
    blends the source with what lies beneath, or a grazed rim of zero
    thickness. Merged, the plunge-from-above surface, which reads the depth
    map, agrees with the gaps there."""
    from layers import Gaps
    pix = gaps.pixel_index()
    if pix.size == 0:
        return depth_map, gaps
    top = depth_map.astype(np.float64).ravel()
    rank = np.arange(pix.size) - gaps.offsets[pix]
    open_col = np.ones(top.size, bool)          # still open down from the top
    merged = np.zeros(pix.size, bool)
    for k in range(int(rank.max()) + 1):
        i = np.flatnonzero(rank == k)
        i = i[open_col[pix[i]]]
        hit = np.abs(gaps.ceil[i] - top[pix[i]]) <= TOP_EPS
        top[pix[i[hit]]] = gaps.floor[i[hit]]
        merged[i[hit]] = True
        open_col[pix[i[~hit]]] = False
        if not hit.any():
            break
    if not merged.any():
        return depth_map, gaps
    keep = ~merged
    return (top.reshape(depth_map.shape).astype(depth_map.dtype),
            Gaps.from_lists(gaps.shape, pix[keep], gaps.ceil[keep], gaps.floor[keep]))


def _shared_gaps(gaps):
    """*gaps* without those whose air no column beside them shares: a gap
    is kept where one of its 8 neighbours has a gap overlapping it in
    depth. A lone gap column is a feature narrower than a pixel that only
    some pixel centres land in -- a faceted wall leaning out a hair, a
    blade along a crease -- which the grid can't resolve, though a Lollipop's
    rim, filling only a sliver of depth in a column at its radius, fits
    into it. Taken as solid, it can only cost cuts, never gouge."""
    from layers import Gaps
    pix = gaps.pixel_index()
    if pix.size == 0:
        return gaps
    H, W = gaps.shape
    r, c = np.divmod(pix, W)
    counts = np.diff(gaps.offsets)
    shared = np.zeros(pix.size, bool)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            rr, cc = r + dr, c + dc
            inside = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
            q = np.where(inside, rr * W + cc, 0)
            for k in range(int(counts.max())):
                has = inside & (k < counts[q])
                j = np.where(has, gaps.offsets[q] + k, 0)
                shared |= (has & (gaps.ceil[j] < gaps.floor)
                           & (gaps.floor[j] > gaps.ceil))
    if shared.all():
        return gaps
    return Gaps.from_lists(gaps.shape, pix[shared], gaps.ceil[shared], gaps.floor[shared])


def _closed_gaps(gaps):
    """*gaps* without those whose floor lies at full depth (within
    OPEN_BOTTOM_TOL), i.e. the enclosed gaps of layers.overhang_masks."""
    from layers import Gaps
    keep = gaps.floor < 1.0 - OPEN_BOTTOM_TOL
    if keep.all():
        return gaps
    pix = gaps.pixel_index()
    return Gaps.from_lists(gaps.shape, pix[keep], gaps.ceil[keep], gaps.floor[keep])


def _enclosed_reach(picks, shape, k_rad):
    """Tool positions whose footprint takes in a column where the band
    covering that column picked an enclosed gap (floor above full depth).
    *picks* are (F, C, active, band) per band, band a footprint mask."""
    from grey_morphology import banded_grey_dilation
    H, W = shape
    enclosed = [p[2] & (p[0] < 1.0 - OPEN_BOTTOM_TOL) for p in picks]
    bands = [band for *_, band in picks]
    target = np.zeros(shape, bool)
    for r0, r1, c0, c1 in _windows(np.logical_or.reduce(enclosed), k_rad + 1, shape):
        R0, R1 = max(0, r0 - k_rad), min(H, r1 + k_rad)
        C0, C1 = max(0, c0 - k_rad), min(W, c1 + k_rad)
        # A flat dilation of 0/1 masks: footprints are point-symmetric, so
        # it gives the positions whose footprint holds an enclosed column.
        win = banded_grey_dilation(
            [e[R0:R1, C0:C1].astype(np.float32) for e in enclosed], bands) > 0.5
        target[r0:r1, c0:c1] |= win[r0 - R0:r1 - R0, c0 - C0:c1 - C0]
    return target


def _gather_gaps(gaps, src_pix, new_shape):
    """Gaps for a new grid whose pixel i takes column src_pix[i] of *gaps*
    (src_pix < 0: no gaps)."""
    from layers import Gaps
    src_pix = np.asarray(src_pix, np.int64)
    valid = src_pix >= 0
    src = np.where(valid, src_pix, 0)
    start = gaps.offsets[src]
    n = np.where(valid, gaps.offsets[src + 1] - start, 0)
    total = int(n.sum())
    if total == 0:
        return Gaps.empty(new_shape)
    new_pix = np.repeat(np.arange(src_pix.size), n)
    k = np.arange(total) - np.repeat(np.cumsum(n) - n, n)
    gi = start[new_pix] + k
    return Gaps.from_lists(new_shape, new_pix, gaps.ceil[gi], gaps.floor[gi])


def _resample_gaps(gaps, new_shape):
    """Nearest-column resample of *gaps* onto *new_shape*, with the corner-
    aligned grid scipy.ndimage.zoom uses."""
    H, W = gaps.shape
    H2, W2 = new_shape
    rr = np.rint(np.arange(H2) * (H - 1) / max(H2 - 1, 1)).astype(np.int64)
    cc = np.rint(np.arange(W2) * (W - 1) / max(W2 - 1, 1)).astype(np.int64)
    src = (rr[:, None] * W + cc[None, :]).ravel()
    return _gather_gaps(gaps, src, new_shape)


def _windows(mask, pad, shape, max_windows=64):
    """Disjoint boxes (r0, r1, c0, c1) covering mask's connected components,
    each grown by *pad* and clipped to *shape*. Overlapping boxes are merged,
    so every component lies wholly inside exactly one box; one box around
    everything when there are more than max_windows components."""
    from scipy.ndimage import find_objects, label
    H, W = shape
    lab, n = label(mask, structure=np.ones((3, 3), bool))
    if n == 0:
        return []
    if n > max_windows:
        rows, cols = np.nonzero(mask)
        found = [(rows.min(), rows.max() + 1, cols.min(), cols.max() + 1)]
    else:
        found = [(s[0].start, s[0].stop, s[1].start, s[1].stop)
                 for s in find_objects(lab)]
    boxes = [(max(0, r0 - pad), min(H, r1 + pad), max(0, c0 - pad), min(W, c1 + pad))
             for r0, r1, c0, c1 in found]
    merged = True
    while merged:
        merged = False
        out = []
        for b in boxes:
            for i, o in enumerate(out):
                if b[0] < o[1] and o[0] < b[1] and b[2] < o[3] and o[2] < b[3]:
                    out[i] = (min(b[0], o[0]), max(b[1], o[1]),
                              min(b[2], o[2]), max(b[3], o[3]))
                    merged = True
                    break
            else:
                out.append(b)
        boxes = out
    return boxes


def _sample(field, pts):
    from scipy.ndimage import map_coordinates
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    return map_coordinates(field, [pts[:, 0], pts[:, 1]], order=1, mode='nearest')


def _segment_free(field, p, q, thr):
    """True if *field* (bilinear) stays >= thr along the straight line p->q,
    sampled at most half a pixel apart."""
    p, q = np.asarray(p, np.float64), np.asarray(q, np.float64)
    n = max(2, int(np.ceil(np.hypot(*(q - p)) / 0.5)) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return bool(np.all(_sample(field, p + (q - p) * t) >= thr))


def _length_below(field, p, q, thr):
    """Length (px) of the straight line p->q along which *field* (bilinear)
    lies below thr, sampled at most half a pixel apart."""
    p, q = np.asarray(p, np.float64), np.asarray(q, np.float64)
    length = float(np.hypot(*(q - p)))
    n = max(2, int(np.ceil(length / 0.5)) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return length * float(np.mean(_sample(field, p + (q - p) * t) < thr))


def _bridge_gaps(pts, in_u, closed, max_len):
    """in_u with every stretch outside the zone that lies between two points
    inside it and spans at most max_len of contour arc length marked inside.
    For a closed contour pts holds each point once and wraps around."""
    n = len(pts)
    if in_u.all() or not in_u.any():
        return in_u
    nxt = np.roll(pts, -1, axis=0) if closed else pts[1:]
    seg = np.hypot(*(nxt - pts[:len(nxt)]).T)
    t = int(np.argmax(in_u)) if closed else 0
    order = (np.arange(n) + t) % n
    u = in_u[order]
    cum = np.r_[0.0, np.cumsum(seg[order] if closed else seg)]
    edges = np.diff(np.r_[0, (~u).astype(np.int8), 0])
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if a == 0 or (b == n and not closed):
            continue
        if cum[b] - cum[a - 1] <= max_len:
            u[a:b] = True
    out = np.empty_like(in_u)
    out[order] = u
    return out


def _split_runs(pts, in_u, closed, max_gap):
    """Split a contour into runs of points inside the undercut zone, each
    extended by one neighbouring point outside it (which lies in clear sky)
    where there is one. Stretches outside the zone of at most max_gap arc
    length between two runs are kept in the run: the contour is free
    throughout, and following it is cheaper than an escape and re-entry.
    Returns [(points, is_closed)]."""
    if closed:
        pts, in_u = pts[:-1], in_u[:-1]
    in_u = _bridge_gaps(pts, in_u, closed, max_gap)
    if closed:
        if in_u.all():
            return [(pts, True)]
        k = int(np.argmin(in_u))            # first point outside the zone
        pts, in_u = np.roll(pts, -k, axis=0), np.roll(in_u, -k)
        pts = np.vstack([pts, pts[:1]])
        in_u = np.append(in_u, in_u[0])
    n = len(pts)
    edges = np.diff(np.r_[0, in_u.astype(np.int8), 0])
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    runs = []
    for i0, i1 in zip(starts, stops):       # in_u[i0:i1] all True
        a, b = max(i0 - 1, 0), min(i1 + 1, n)
        if b - a >= 2:
            runs.append((pts[a:b], False))
    return runs


def _simplify_parts(pts, lead, tol, lead_tol):
    """simplify_line over each stretch of *pts* whose *lead* flag doesn't
    change, at *lead_tol* on lead paths and *tol* elsewhere. Each stretch
    runs on to the next one's first point, so the pieces join exactly."""
    from algorithms import simplify_line
    edges = np.flatnonzero(lead[1:] != lead[:-1]) + 1
    out = []
    for a, b in zip(np.r_[0, edges], np.r_[edges, len(pts)]):
        piece = pts[a:min(b + 1, len(pts))]
        if len(piece) >= 2:
            piece = simplify_line(piece, lead_tol if lead[a] else tol)
        out.extend(piece if not out else piece[1:])
    return out


def _disk_dilation(mask, radius_px):
    """binary_dilation of *mask* by the disk of pixel offsets (i, j) with
    i^2 + j^2 <= radius_px^2. A pixel is in it when its nearest pixel of
    *mask* is, by their exact integer squared offset. The distance
    transform that finds the nearest pixel costs the same for any radius,
    where a binary dilation's cost grows with the disk's area."""
    from scipy.ndimage import distance_transform_edt
    near = distance_transform_edt(~mask, return_distances=False,
                                  return_indices=True)
    ii, jj = np.indices(mask.shape)
    return (ii - near[0]) ** 2 + (jj - near[1]) ** 2 <= radius_px ** 2


class _Level:
    """Free-space data of one depth level, on a crop of the canvas."""

    def __init__(self, d, r0, c0, g, g_sky, eps):
        from scipy.ndimage import binary_dilation, binary_erosion
        from skimage.graph import MCP_Geometric
        self.d, self.r0, self.c0 = d, r0, c0
        self.g, self.g_sky, self.eps = g, g_sky, eps
        self.free = g >= -eps
        sky = g_sky >= -eps
        square = np.ones((3, 3), bool)
        domain = binary_erosion(self.free, structure=square)
        starts = binary_erosion(sky, structure=square) & domain
        self.starts = starts
        self.reachable = starts.any()
        self.cum = None
        if self.reachable:
            # Every path into the sky set enters through its frontier, so
            # the search runs only through the free pixels outside the sky
            # (the band) and seeds at the frontier pixels next to it; the
            # rest of the sky is reached already. Each window of the band
            # gets its own search.
            band = domain & ~starts
            frontier = starts & ~binary_erosion(starts, structure=square)
            seeds = frontier & binary_dilation(band, structure=square)
            passable = band | seeds
            self.cum = np.where(starts, 0.0, np.inf)
            self.searches = []
            for b0, b1, b2, b3 in _windows(band, 1, g.shape):
                win = (slice(b0, b1), slice(b2, b3))
                win_seeds = list(zip(*np.nonzero(seeds[win])))
                if not win_seeds:
                    continue        # enclosed: no escape, cum stays inf
                mcp = MCP_Geometric(np.where(passable[win], 1.0, np.inf),
                                    fully_connected=True)
                cum, _ = mcp.find_costs(win_seeds)
                inside = band[win]
                self.cum[win][inside] = cum[inside]
                self.searches.append((b0, b1, b2, b3, mcp))
            from scipy.ndimage import minimum_filter
            # Same reach as connect()'s search, so the estimate never calls
            # a point unreachable that connect() could join.
            self.cum_near = minimum_filter(self.cum, size=5, mode='constant',
                                           cval=np.inf)

    def connect(self, q):
        """Escape route from contour point q to open sky, as (cost_px,
        pixel path from a sky pixel to the pixel joined to q), or None."""
        if not self.reachable:
            return None
        H, W = self.g.shape
        r, c = int(round(q[0])), int(round(q[1]))
        best = None
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                rr, cc = r + dr, c + dc
                if not (0 <= rr < H and 0 <= cc < W) or not np.isfinite(self.cum[rr, cc]):
                    continue
                cost = self.cum[rr, cc] + math.hypot(rr - q[0], cc - q[1])
                if best is not None and cost >= best[0]:
                    continue
                if _segment_free(self.g, q, (rr, cc), -2.0 * self.eps - 1e-9):
                    best = (cost, (rr, cc))
        if best is None:
            return None
        if self.starts[best[1]]:
            return best[0], np.asarray([best[1]], np.float64)
        br, bc = best[1]
        for b0, b1, b2, b3, mcp in self.searches:
            if b0 <= br < b1 and b2 <= bc < b3:
                path = np.asarray(mcp.traceback((br - b0, bc - b2)), np.float64)
                return best[0], path + (b0, b2)
        return None

    def escape_estimate(self, q):
        """Estimated escape cost (px) from point q to open sky, at most the
        cost connect() finds, or inf."""
        if not self.reachable:
            return math.inf
        H, W = self.g.shape
        r = min(max(int(round(q[0])), 0), H - 1)
        c = min(max(int(round(q[1])), 0), W - 1)
        return float(self.cum_near[r, c])

    def seam_order(self, pts):
        """Indices of a closed ring's points, cheapest estimated escape
        first."""
        H, W = self.g.shape
        rr = np.clip(np.rint(pts[:, 0]).astype(int), 0, H - 1)
        cc = np.clip(np.rint(pts[:, 1]).astype(int), 0, W - 1)
        est = self.cum_near[rr, cc] if self.reachable else np.full(len(pts), np.inf)
        return np.argsort(est, kind='stable'), est


def compute_undercut_toolpath(
        depth_map, gaps, tool, z_increment_mm, stepover_pct, max_depth,
        width_mm, height_mm, origin="Bottom-Left", feed_rate=800.0,
        previous_result=None, z_safe=5.0, feed_rapid=3000.0,
        cut_direction="Climb", extra_offset_mm=0.0, open_undercuts="cut",
        n_grey_levels=65536, progress=None, erosion_cache=None,
        erosion_cache_key=None, z_range=(0.0, 1.0)):
    """Plan undercut roughing and finishing at uniform depth levels.

    Parameters
    ----------
    depth_map      : 2-D float32 [0, 1] composite depth map (1.0 = max_depth)
    gaps           : layers.Gaps on the same grid -- the air below the top
                     surface that only a sideways move can reach
    tool           : Tool with an undercut profile (tool.UNDERCUT_PROFILES)
    z_increment_mm : spacing between depth levels
    stepover_pct   : spacing between rings, % of the head diameter
    cut_direction  : "Either" | "Climb" | "Conventional"; Climb keeps the
                     uncut material on the right of travel, as in Contour
    extra_offset_mm: stock to leave on every surface (Minkowski allowance)
    open_undercuts : what to do with gaps whose floor reaches full depth
                     (open below, machinable from the back once the stock
                     is turned over):
                     "cut"   -- cut them like enclosed ones;
                     "solid" -- take them as solid (the back is still
                                uncut), so only enclosed gaps are cut;
                     "air"   -- keep them as air the tool may move through
                                (the back is already cut), but cut only
                                where the tool reaches an enclosed gap
    previous_result: the prior step's ToolPath.result; passed through as
                     this step's result (see README.md)
    z_range        : (lo, hi), normalised, 0 <= lo < hi <= 1 -- the levels
                     lie in (lo, hi], hi being the deepest one

    At each level d the tool fits at a pixel if its underside clears the
    floor below and its top (and neck) clears the ceiling above, in each
    column both taken from the gap the tool's underside is in there
    (_floor_ceil_at, per band of underside height), or if it can reach d by a
    vertical plunge from above (clear sky). g, the larger of the two
    clearances, is >= 0 exactly where the tool fits; its zero contour is the
    waterline and its distance transform gives the roughing rings. Only
    ring stretches outside clear sky are cut; every chain of them starts and
    ends with an escape path to clear sky at the level's depth.
    """
    from scipy.ndimage import distance_transform_edt, label
    from grey_morphology import (banded_grey_dilation, banded_grey_erosion,
                                 grey_dilation, grey_erosion)
    from skimage.measure import find_contours
    from algorithms import (_build_kernel, _retract_breakeven_mm, _stored_surface,
                            band_levels, check_z_range)

    if progress is None:
        progress = lambda pct, msg: None
    if tool.profile not in UNDERCUT_PROFILES:
        raise ValueError(f"Undercut needs a Lollipop, T-Slot or Dovetail tool, "
                         f"not {tool.profile!r}.")
    err = undercut_geometry_error(tool)
    if err:
        raise ValueError(err)
    if z_increment_mm <= 0.0:
        raise ValueError("Step-down must be greater than 0.")
    if stepover_pct <= 0.0:
        raise ValueError("Step-over must be greater than 0.")
    z_lo, z_hi = check_z_range(z_range)
    warnings = []

    def warn(msg, pct):
        warnings.append(msg)
        progress(pct, "Warning: " + msg)

    if open_undercuts not in ("cut", "solid", "air"):
        raise ValueError(f"Unknown open_undercuts mode {open_undercuts!r}.")
    depth_map, gaps = _open_to_sky(depth_map, gaps)
    gaps = _shared_gaps(gaps)
    has_gaps = gaps.floor.size > 0
    has_targets = (has_gaps if open_undercuts == "cut"
                   else bool((gaps.floor < 1.0 - OPEN_BOTTOM_TOL).any()))
    if open_undercuts == "solid":
        gaps = _closed_gaps(gaps)

    # ── Square pixels ─────────────────────────────────────────────────────
    H, W = depth_map.shape
    in_shape = (H, W)
    px_per_mm_x = W / width_mm
    px_per_mm_y = H / height_mm
    if px_per_mm_x != px_per_mm_y:
        from scipy.ndimage import zoom as _zoom
        target = max(px_per_mm_x, px_per_mm_y)
        zy, zx = target / px_per_mm_y, target / px_per_mm_x
        progress(0, "Resampling to square pixels…")
        depth_map = _zoom(depth_map, (zy, zx), order=1).astype(np.float32)
        if previous_result is not None:
            previous_result = _zoom(previous_result, (zy, zx), order=1).astype(np.float32)
        gaps = _resample_gaps(gaps, depth_map.shape)
        H, W = depth_map.shape
    px_per_mm = W / width_mm
    W_mm = (W - 1) / px_per_mm
    H_mm = (H - 1) / px_per_mm
    ox = {"Bottom-Left": 0, "Bottom-Right": W_mm, "Top-Left": 0,
          "Top-Right": W_mm, "Center": W_mm / 2}.get(origin, 0)
    oy = {"Bottom-Left": 0, "Bottom-Right": 0, "Top-Left": H_mm,
          "Top-Right": H_mm, "Center": H_mm / 2}.get(origin, 0)

    eps = 0.5 / max(n_grey_levels - 1, 1)
    depth32 = depth_map.astype(np.float32, copy=False)

    # ── Kernels and the plunge-from-above surface ─────────────────────────
    progress(0, "Building tool geometry…")
    lo, hi, fp = build_undercut_kernels(tool, px_per_mm, max_depth, extra_offset_mm)
    k_rad = fp.shape[0] // 2
    real_kernel, real_fp = _build_kernel(equivalent_2p5d_tool(tool), px_per_mm,
                                         max_depth)
    cache_key = (erosion_cache_key, 'undercut', extra_offset_mm)
    cached = erosion_cache.get(cache_key) if erosion_cache is not None else None
    if cached is not None and cached[0].shape == depth_map.shape:
        center25, accessible = cached
    else:
        progress(2, "Computing plunge-accessible depth…")
        center25 = grey_erosion(depth32, footprint=fp, structure=-lo)
        center_real = grey_erosion(depth32, footprint=real_fp,
                                   structure=-real_kernel.astype(np.float64))
        # accessible is stored as uint16 codes (unit_map) and used as their
        # decoded values, so a cache hit gives the same step; center25 is
        # compared with the gaps' depths at the half-grey-level tolerance
        # and stays float32.
        accessible = unit_map.encode(np.clip(grey_dilation(
            np.clip(center_real, 0.0, 1.0), footprint=real_fp,
            structure=-real_kernel.astype(np.float64)), 0.0, 1.0))
        if erosion_cache is not None:
            erosion_cache[cache_key] = (center25, accessible)
    accessible_codes = accessible
    accessible = accessible_decoded = unit_map.decode(accessible)
    shank = _shank_limit(depth_map, tool, px_per_mm, max_depth, extra_offset_mm)
    sky_limit = center25 if shank is None else np.minimum(center25, shank)
    # A Lollipop's underside rises up to R above its tip, so a column at the
    # head's rim can lie in a gap above the one the tip is in. Each band of
    # the footprint picks its gaps at its own underside depth. A wrong pick
    # only rejects positions next to solid thinner than half a band, so
    # bands are a pixel's worth of depth thick, but at most MAX_BANDS.
    lo_span = float(lo[fp].max() - lo[fp].min())
    bands = _lo_bands(lo, fp, max(1.0 / (px_per_mm * max_depth), lo_span / MAX_BANDS))
    band_lo = np.array([b[0] for b in bands])

    gap_pix = gaps.pixel_index()
    if not has_gaps:
        warn("The step's sources have no undercuts.", 100)
    elif not has_targets:
        warn("The step's sources have no enclosed undercuts.", 100)
    # One picker per band, each following its band's underside depth down
    # through the levels. Where all bands pick alike, the picks of the band
    # nearest the tip (smallest lo, depth b_max) serve the whole footprint.
    gap_order = np.argsort(gaps.ceil, kind="stable")
    ceil_sorted = gaps.ceil[gap_order]
    pickers = [_GapPicker(gaps, gap_pix, depth_map, gap_order, ceil_sorted)
               for _ in bands]
    i_lo_min = int(np.argmin(band_lo))

    # ── Levels ────────────────────────────────────────────────────────────
    levels = band_levels((z_lo, z_hi), z_increment_mm, max_depth)
    step_px = max(stepover_pct / 100.0 * tool.diameter_mm * px_per_mm, 1.0)
    max_rings = int(np.ceil(tool.diameter_mm * px_per_mm / step_px)) + 2
    reverse = (cut_direction == "Climb")
    either = (cut_direction == "Either")
    # A path back keeps half a step-over from the wall just cut, and never
    # less than RETRACE_CLEARANCE_PX: so many rings outside the last one.
    back_rings = int(math.ceil(max(0.5 * step_px, RETRACE_CLEARANCE_PX) / step_px - 1e-9))
    rapid_ratio = feed_rate / feed_rapid if feed_rapid > 0 else 0.0
    thr_link = -2.0 * eps - 1e-9

    chains = []          # dict(level, pts (global row, col), lead mask)
    u_union = np.zeros((H, W), bool)
    n_unreachable = 0

    for li, d in enumerate(levels):
        progress(5 + 85 * li / len(levels),
                 f"Level {li + 1}/{len(levels)} ({d * max_depth:.2f} mm)…")
        b_min, b_max = d - band_lo.max(), d - band_lo.min()
        n_min, n_max = np.searchsorted(ceil_sorted, [b_min, b_max], side="left")
        if n_max == 0:
            continue
        # Bands pick the same gaps wherever no ceiling lies between their
        # underside depths; then one pass over the whole footprint does.
        if n_max > n_min:
            picks = [picker.advance(d - lo_mid) + (band,)
                     for picker, (lo_mid, band) in zip(pickers, bands)]
        else:
            picks = [pickers[i_lo_min].advance(b_max) + (fp,)]
        active = np.logical_or.reduce([p[2] for p in picks])
        g_sky = sky_limit - d
        g = g_sky.copy()
        for r0, r1, c0, c1 in _windows(active, k_rad + 1, (H, W)):
            R0, R1 = max(0, r0 - k_rad), min(H, r1 + k_rad)
            C0, C1 = max(0, c0 - k_rad), min(W, c1 + k_rad)
            bands_k = [band for *_, band in picks]
            center_k = banded_grey_erosion([F[R0:R1, C0:C1] for F, *_ in picks],
                                           bands_k, -lo)
            ceil_k = banded_grey_dilation([C[R0:R1, C0:C1] for _, C, *_ in picks],
                                          bands_k, hi)
            g_gap = np.minimum(center_k - d, d - ceil_k)
            if shank is not None:
                g_gap = np.minimum(g_gap, shank[R0:R1, C0:C1] - d)
            ir0, ic0 = r0 - R0, c0 - C0
            inner = g_gap[ir0:ir0 + (r1 - r0), ic0:ic0 + (c1 - c0)]
            g[r0:r1, c0:c1] = np.maximum(inner, g_sky[r0:r1, c0:c1])

        undercut = (g >= -eps) & (g_sky < -eps)
        if open_undercuts == "air":
            # Where the tool fits, it lies inside the gap each column of its
            # footprint picked, so it is in enclosed air exactly where a
            # column of a band picked an enclosed gap.
            target = _enclosed_reach(picks, (H, W), k_rad)
            undercut_cut = undercut & target
        else:
            target, undercut_cut = None, undercut
        if not undercut_cut.any():
            continue
        u_union |= undercut_cut
        # A straight link between rings at this depth replaces escape +
        # retract + plunge + re-entry; take it up to the length whose feed
        # time equals the retract it saves, and never less than a tool width.
        link_max_px = max(tool.diameter_mm, _retract_breakeven_mm(
            feed_rate, feed_rapid, z_safe, d * max_depth)) * px_per_mm
        pad = 2 * k_rad + int(np.ceil(max_rings * step_px)) + 8
        for r0, r1, c0, c1 in _windows(undercut_cut, pad, (H, W)):
            lev = _Level(d, r0, c0, g[r0:r1, c0:c1], g_sky[r0:r1, c0:c1], eps)
            u_crop = undercut_cut[r0:r1, c0:c1]
            if not u_crop.any():
                continue
            target_crop = (None if target is None
                           else target[r0:r1, c0:c1].astype(np.float64))

            # Rings, outermost (nearest open sky) first, waterline last.
            edt = distance_transform_edt(lev.free)
            # Ring j lies where edt = j * step_px (the waterline, j = 0, at
            # g's zero contour). Once ring j is cut, every free point
            # outside clear sky with edt >= j * step_px has been swept;
            # in clear sky nothing is left to cut, and neither is it with
            # Open undercuts "air" where the head can't be in enclosed air
            # (the back has cut that air already).
            clear = lev.g_sky >= -eps
            if target_crop is not None:
                clear |= target_crop <= 0.0
            room = np.where(clear, ROOM_SKY, edt)
            # Connected undercut regions of this level: a way back stays in
            # one, so regions are still cut one after the other.
            u_lab, _ = label(u_crop, structure=np.ones((3, 3), bool))
            u_near = distance_transform_edt(u_lab == 0, return_distances=False,
                                            return_indices=True)
            # Pixels that vouch for a contour point beside them: free
            # undercut pixels, and blocked pixels where the gap takes away
            # at least GAP_GAIN_MIN of the plunge's collision. Between a
            # clear-sky pixel and a blocked one, g's zero contour lies
            # outside g_sky's wherever g exceeds g_sky at the blocked one,
            # but a gap that helps only once the tool is deep in collision
            # (a pixel-thin overhang its head can't reach at this depth)
            # leaves g well below zero there: the interpolation alone
            # moves the waterline then, not room the gap gives.
            g_c, gs_c = lev.g, lev.g_sky
            credible = (u_crop | ((g_c < -eps) & (gs_c < -eps)
                                  & (g_c - gs_c >= -GAP_GAIN_MIN * gs_c)))
            if target_crop is not None:
                credible &= target_crop > 0.0
            credible = credible.astype(np.float64)

            def run_region(pts):
                """The region most of *pts* lie in, each point taken at its
                nearest undercut pixel (contours run on sub-pixel points
                along the region's edge)."""
                r = np.clip(np.rint(pts[:, 0]).astype(np.int64), 0, u_lab.shape[0] - 1)
                c = np.clip(np.rint(pts[:, 1]).astype(np.int64), 0, u_lab.shape[1] - 1)
                return int(np.bincount(u_lab[u_near[0][r, c], u_near[1][r, c]]).argmax())
            ring_runs = []
            for j in range(max_rings, -1, -1):
                raw = (find_contours(lev.g, -eps) if j == 0
                       else find_contours(edt, j * step_px))
                runs_j = []
                for c in raw:
                    if len(c) < 2:
                        continue
                    if reverse:
                        c = c[::-1]
                    closed = np.allclose(c[0], c[-1])
                    # Undercut only where the gap gives more room than a
                    # plunge: on a waterline the sky alone forms, g and
                    # g_sky are equal and sit at the threshold, where a test
                    # of g_sky alone flips from point to point. A pixel
                    # beside the point must also vouch for the room
                    # (credible above).
                    gs = _sample(lev.g_sky, c)
                    in_u = ((gs < -eps) & (_sample(lev.g, c) - gs > eps)
                            & (_sample(credible, c) > 0.0))
                    if target_crop is not None:
                        in_u &= _sample(target_crop, c) > 0.0
                    if not in_u.any():
                        continue
                    runs_j.extend(_split_runs(c, in_u, closed, link_max_px))
                if runs_j:
                    ring_runs.append((j, runs_j))
            if not ring_runs:
                continue

            # Chains: greedy nearest within each ring, linked straight when
            # the link stays free and short, else back along an open run
            # cut earlier at this level when that is cheaper than an
            # escape, else escaped to open sky.
            cur = None          # current chain's points (crop coords)
            cur_lead = None     # per point: on a lead path to or from open sky
            cur_pos = None
            # Runs cut at this level so far, in cutting order: (j, points as
            # cut, length, closed, index of the chain that cuts them, region).
            cut_runs = []
            cur_after = set()   # earlier chains the current one goes back along

            def close_chain():
                nonlocal cur, cur_lead
                if cur is None:
                    return
                out = lev.connect(cur[-1])
                # With no escape from the chain's end, retrace the chain
                # itself back to the open sky it started from.
                if out is not None:
                    tail, tail_lead = out[1][::-1], np.ones(len(out[1]), bool)
                else:
                    tail, tail_lead = cur[-2::-1], cur_lead[-2::-1]
                pts = np.vstack([cur, tail])
                chains.append({'level': li,
                               'pts': pts + (r0, c0),
                               'lead': np.concatenate([cur_lead, tail_lead]),
                               'after': sorted(cur_after)})
                cur = cur_lead = None
                cur_after.clear()

            def onto_ring_ok(p, q, j):
                """True if the straight move p->q onto ring j crosses
                material the region's cut rings haven't swept yet (room
                below the ring cut last) only for about the distance to
                ring j, with a step-over and a pixel to spare for a slanted
                approach: a move along the rings would cut the next ring's
                material ahead of it."""
                j_last = cut_runs[-1][0]
                return (_length_below(room, p, q, j_last * step_px - 0.5)
                        <= (j_last - j + 1) * step_px + 1.0)

            def route_back(pts, closed, j):
                """A way from the chain's end to the run *pts* of ring j
                along an open run cut earlier at this level, traversed
                backwards, at least back_rings rings outside the ring cut
                last, so the tool keeps its clearance from the wall just cut
                and moves only through swept material. The run gone back
                along lies in the region of the run cut last, which is the
                region of *pts* (chains are built one region at a time).
                Taken only when its
                length is below the escape, retract, rapid, plunge and
                lead-in it replaces. Returns (points, seam, index of the
                chain that cut the run) or None."""
                if not cut_runs:
                    return None
                j_last, region = cut_runs[-1][0], cut_runs[-1][5]
                est_out = lev.escape_estimate(cur_pos)
                cands = sorted(
                    (np.hypot(*(arc[-1] - cur_pos)) + length, n, arc, ci)
                    for n, (jm, arc, length, is_closed, ci, rg) in enumerate(cut_runs)
                    if not is_closed and jm >= j_last + back_rings and rg == region)
                for back_len, _, arc, ci in cands[:8]:
                    if not (_segment_free(lev.g, cur_pos, arc[-1], thr_link)
                            and _segment_free(room, cur_pos, arc[-1],
                                              j_last * step_px - 0.5)):
                        continue
                    start = arc[0]
                    if closed:
                        dd = np.hypot(pts[:, 0] - start[0], pts[:, 1] - start[1])
                        ks = np.argsort(dd)[:12]
                    else:
                        ks = [0]
                    for k in ks:
                        q = pts[k]
                        total = back_len + np.hypot(*(q - start))
                        budget = (link_max_px + est_out + lev.escape_estimate(q)
                                  + np.hypot(*(q - cur_pos)) * rapid_ratio)
                        if total > budget:
                            continue
                        if (_segment_free(lev.g, start, q, thr_link)
                                and onto_ring_ok(start, q, j)):
                            return arc[::-1], (int(k) if closed else None), ci
                return None

            # Chains are built one region at a time, its rings outermost
            # first, so a region's adjacent stretches follow each other and
            # can be linked; built ring by ring across the regions, they
            # would be separated by the other regions' stretches.
            by_region = {}
            for j, runs_j in ring_runs:
                for run in runs_j:
                    by_region.setdefault(run_region(run[0]), {}).setdefault(j, []).append(run)
            for region in sorted(by_region):
                close_chain()
                cur_pos = None
                for j in sorted(by_region[region], reverse=True):
                    remaining = list(by_region[region][j])
                    while remaining:
                        # Pick the nearest run (any point of a closed ring; with
                        # Either, either end of an open one).
                        if cur_pos is None:
                            pick, seam, flip = 0, None, False
                        else:
                            best = None
                            for i, (pts, closed) in enumerate(remaining):
                                cand = (pts if closed else
                                        pts[[0, -1]] if either else pts[:1])
                                dd = np.hypot(cand[:, 0] - cur_pos[0], cand[:, 1] - cur_pos[1])
                                k = int(np.argmin(dd))
                                if best is None or dd[k] < best[0]:
                                    best = (dd[k], i, k if closed else None,
                                            not closed and k == 1)
                            _, pick, seam, flip = best
                        pts, closed = remaining.pop(pick)
                        if flip:
                            pts = pts[::-1]

                        linked, via = False, None
                        if cur is not None:
                            if closed:
                                dd = np.hypot(pts[:, 0] - cur_pos[0], pts[:, 1] - cur_pos[1])
                                for k in np.argsort(dd)[:12]:
                                    if dd[k] > link_max_px:
                                        break
                                    if (_segment_free(lev.g, cur_pos, pts[k], thr_link)
                                            and onto_ring_ok(cur_pos, pts[k], j)):
                                        seam, linked = int(k), True
                                        break
                            elif (np.hypot(*(pts[0] - cur_pos)) <= link_max_px
                                  and _segment_free(lev.g, cur_pos, pts[0], thr_link)
                                  and onto_ring_ok(cur_pos, pts[0], j)):
                                linked = True
                            if not linked:
                                back = route_back(pts, closed, j)
                                if back is not None:
                                    via, back_seam, ci = back
                                    linked = True
                                    if ci != len(chains):
                                        cur_after.add(ci)
                                    if closed:
                                        seam = back_seam
                        if not linked:
                            close_chain()
                            if closed:
                                order, est = lev.seam_order(pts)
                                seam = None
                                for k in order[:8]:
                                    if not np.isfinite(est[k]):
                                        break
                                    if lev.connect(pts[k]) is not None:
                                        seam = int(k)
                                        break
                                if seam is None:
                                    n_unreachable += 1
                                    continue
                            route = lev.connect(pts[seam] if closed else pts[0])
                            if route is None:
                                n_unreachable += 1
                                continue
                        if closed:
                            ring = np.vstack([np.roll(pts, -seam, axis=0),
                                              np.roll(pts, -seam, axis=0)[:1]])
                        else:
                            ring = pts
                        if linked:
                            add = ring if via is None else np.vstack([via, ring])
                            cur = np.vstack([cur, add])
                            cur_lead = np.concatenate([cur_lead, np.zeros(len(add), bool)])
                        else:
                            cur = np.vstack([route[1], ring])
                            cur_lead = np.concatenate([np.ones(len(route[1]), bool),
                                                       np.zeros(len(ring), bool)])
                        cut_runs.append((j, ring, float(np.hypot(*np.diff(ring, axis=0).T).sum()),
                                         closed, len(chains), region))
                        cur_pos = cur[-1]
            close_chain()

    if n_unreachable:
        warn(f"{n_unreachable} undercut stretch{'es' if n_unreachable != 1 else ''} "
             f"cannot be reached sideways from open sky at its level and "
             f"{'were' if n_unreachable != 1 else 'was'} skipped.", 90)
    if has_targets and not chains:
        warn("No undercut is reachable with this tool (check the neck "
             "diameter, neck length and shank diameter).", 90)

    # ── Order: undercut regions nearest-first, levels top-down within each ─
    progress(90, "Ordering…")
    if chains:
        lab, _ = label(u_union, structure=np.ones((3, 3), bool))
        # A chain belongs to the region most of its cutting points lie in,
        # each point taken at its nearest undercut pixel: rings run on
        # sub-pixel contours along the region's edge, so a point's own pixel
        # may lie just outside it.
        near_r, near_c = distance_transform_edt(lab == 0, return_distances=False,
                                                return_indices=True)
        for ch in chains:
            cut = ch['pts'][~ch['lead']]
            if not len(cut):
                cut = ch['pts']
            r = np.clip(np.rint(cut[:, 0]).astype(np.int64), 0, H - 1)
            c = np.clip(np.rint(cut[:, 1]).astype(np.int64), 0, W - 1)
            regions = lab[near_r[r, c], near_c[r, c]]
            ch['region'] = int(np.bincount(regions).argmax())
        # A chain goes back only along runs of its own level's region, so
        # it almost always shares their chains' region; where it doesn't,
        # it joins the region of the earliest of them, which keeps it after
        # them in cutting order. Chains are visited in creation order, so a
        # chain it depends on has its final region already.
        for ch in chains:
            if ch['after']:
                ch['region'] = chains[ch['after'][0]]['region']
        by_region = {}
        for i, ch in enumerate(chains):
            by_region.setdefault(ch['region'], []).append(i)
        ordered, pos = [], None
        pending = {r: sorted(ix, key=lambda i: (chains[i]['level'], i))
                   for r, ix in by_region.items()}
        while pending:
            if pos is None:
                region = min(pending)
            else:
                region = min(pending, key=lambda r: np.hypot(
                    *(chains[pending[r][0]]['pts'][0] - pos)))
            for i in pending.pop(region):
                ordered.append(chains[i])
            pos = ordered[-1]['pts'][-1]
        chains = ordered

    # Rings and links at a pixel, like Contour: that swallows the half-pixel
    # stair-steps of a contour along a wall the pixel grid can only place on
    # whole pixels. Lead paths at half a pixel, so they stay inside the free
    # set eroded by a pixel that they were searched in.
    rdp_tol = 1.0 / px_per_mm
    rdp_lead_tol = 0.5 / px_per_mm
    segments = []
    for ch in chains:
        rc = ch['pts']
        z = -levels[ch['level']] * max_depth
        xs = rc[:, 1] / px_per_mm - ox
        ys = (H - 1 - rc[:, 0]) / px_per_mm - oy
        pts = [(float(x), float(y), z) for x, y in zip(xs, ys)]
        segments.append(_simplify_parts(pts, ch['lead'], rdp_tol, rdp_lead_tol))

    # Links between chains: each chain ends and the next starts in clear sky
    # at its own level. Where the straight move between them, at the
    # shallower of the two levels, stays in clear sky, the chain runs on
    # through it -- rising first at its end if the next level is shallower
    # -- to above the next chain's start, which lies in clear sky at its own
    # level, so G-code generation descends there straight through the air
    # instead of retracting. Taken up to the larger of a tool width and the
    # retract break-even length, like a link at one level.
    for k in range(len(chains) - 1):
        d_a = levels[chains[k]['level']]
        d_b = levels[chains[k + 1]['level']]
        d_t = min(d_a, d_b)
        pe, ps = chains[k]['pts'][-1], chains[k + 1]['pts'][0]
        move_mm = np.hypot(*(ps - pe)) / px_per_mm + (d_a - d_t) * max_depth
        if move_mm > max(tool.diameter_mm, _retract_breakeven_mm(
                feed_rate, feed_rapid, z_safe, d_a * max_depth)):
            continue
        if (_sample(sky_limit, ps)[0] < d_b - eps
                or not _segment_free(sky_limit, pe, ps, d_t - eps)):
            continue
        xe, ye, _ = segments[k][-1]
        xs, ys, _ = segments[k + 1][0]
        z_t = -d_t * max_depth
        if d_t < d_a:
            segments[k].append((xe, ye, z_t))
        segments[k].append((xs, ys, z_t))

    # Material the head sweeps: within its radius of every position where
    # the tool fits under an overhang, on the caller's grid.
    progress(95, "Computing reached overhangs…")
    reach_px = max(tool.diameter_mm / 2.0 - extra_offset_mm, 0.0) * px_per_mm
    if u_union.any() and reach_px >= 1.0:
        reach = _disk_dilation(u_union, reach_px)
    else:
        reach = u_union.copy()
    if reach.shape != in_shape:
        rows = np.minimum((np.arange(in_shape[0]) + 0.5) * H / in_shape[0], H - 1)
        cols = np.minimum((np.arange(in_shape[1]) + 0.5) * W / in_shape[1], W - 1)
        reach = reach[np.ix_(rows.astype(np.int64), cols.astype(np.int64))]

    result = (previous_result.astype(np.float32).copy() if previous_result is not None
              else np.zeros((H, W), np.float32))
    n_cut_levels = len({ch['level'] for ch in chains})
    progress(100, f"Undercut: {len(segments)} chain{'s' if len(segments) != 1 else ''} "
                  f"on {n_cut_levels} level{'s' if n_cut_levels != 1 else ''}.")
    return ToolPath(
        segments=segments, result=result,
        accessible=_stored_surface(accessible, accessible_decoded, accessible_codes),
        undercut_reach=reach,
        metadata={
            'algorithm':       'Undercut',
            'profile':         tool.profile,
            'max_depth':       max_depth,
            'radius_mm':       tool.diameter_mm / 2,
            'neck_diameter_mm': tool.neck_diameter_mm,
            'z_increment_mm':  z_increment_mm,
            'z_range':         (z_lo, z_hi),
            'stepover_pct':    stepover_pct,
            'extra_offset_mm': extra_offset_mm,
            'open_undercuts':  open_undercuts,
            'n_passes':        n_cut_levels,
            'n_unreachable':   n_unreachable,
            'warnings':        warnings,
            'width_mm':        width_mm,
            'height_mm':       height_mm,
            'rdp_tolerance':   rdp_tol,
            'rdp_lead_tolerance': rdp_lead_tol,
        })
