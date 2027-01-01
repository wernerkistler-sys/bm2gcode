"""Scallop toolpaths: finishing rings a constant distance apart on the surface.

Contour's rings are a fixed Z distance apart, which leaves wide gaps on flat
ground; a raster's lines are a fixed XY distance apart, which leaves wide gaps
on walls. Scallop's rings are a fixed distance apart measured along the
tool-centre surface (the grey erosion of the depth map), whatever its slope:
surface_distance computes every pixel's distance along that surface from a
start curve -- the region's edge or a depth contour -- and the rings are the
iso-lines of that distance. For a ball nose the tool-centre surface is the
surface of ball centres moved down by the radius R, so rings s apart leave
cusps of the same height R - sqrt(R^2 - s^2/4) on flat ground and walls
alike. Where the surface has a crease, only a pass along its bottom does, so
the creases get one. See README.md's
"Scallop Pipeline".

Depths are normalised as in algorithms.py: 0 = stock top, 1 = max_depth,
larger = deeper. Distances are in mm.
"""
import numpy as np

import unit_map
from algorithms import (_contour_threshold, _geodesic_link, _order_by_precedence,
                        _retract_breakeven_mm, _spine_walks, check_z_range,
                        compute_air_free_depth, compute_raster_gate_mask,
                        level_clearing_surface, prune_air_segments,
                        simplify_line, simulate_toolpath_result,
                        tolerate_path_offsets)
from toolpath import ToolPath

USE_NUMBA = True          # the compiled solver when numba is installed
_kernel = None            # compiled on first use; False once numba is found missing

SOLVER_TOL_MM = 1e-4      # a smaller drop of a pixel's distance isn't passed on
_BLOCK = 64               # columns per block of the sweep's work list
_EIGHT = np.ones((3, 3), dtype=bool)
# A ring may lie this far beside its ideal line (px), and this far above or
# below the surface (mm, if the source's grey levels are coarser), after
# simplification. Contour allows a whole pixel, but on a wall rings are less
# than a pixel apart.
SIMPLIFY_TOL_PX = 0.25
SIMPLIFY_Z_TOL_MM = 0.02


# ── Distance along the surface ────────────────────────────────────────────

def _get_kernel():
    global _kernel
    if _kernel is None:
        try:
            import numba
        except ImportError:
            _kernel = False
            return _kernel

        @numba.njit(cache=True)
        def _sweep(dist, z, h, mask, todo, block, down, right, tol):
            """One pass over the blocks marked in todo (one row of block
            columns each), in the direction given by down and right. A pixel
            that drops by more than tol marks the blocks around it, those
            still ahead included. Returns how many pixels did."""
            H, W = dist.shape
            n_blocks = todo.shape[1]
            dr = (0, -1, -1, -1, 0, 1, 1, 1)
            dc = (1, 1, 0, -1, -1, -1, 0, 1)
            n_changed = 0
            for ri in range(H):
                r = ri if down else H - 1 - ri
                for bi in range(n_blocks):
                    b = bi if right else n_blocks - 1 - bi
                    if not todo[r, b]:
                        continue
                    todo[r, b] = False
                    c0 = b * block
                    c1 = min(W, c0 + block)
                    for ci in range(c1 - c0):
                        c = c0 + ci if right else c1 - 1 - ci
                        if not mask[r, c]:
                            continue
                        old = float(dist[r, c])
                        if old == 0.0:
                            continue
                        best = old
                        zp = float(z[r, c])
                        for k in range(8):
                            ra, ca = r + dr[k], c + dc[k]
                            if ra < 0 or ca < 0 or ra >= H or ca >= W or not mask[ra, ca]:
                                continue
                            ta = float(dist[ra, ca])
                            if ta == np.inf:
                                continue
                            ax, ay, az = dc[k] * h, dr[k] * h, float(z[ra, ca]) - zp
                            aa = ax * ax + ay * ay + az * az
                            if ta < best:
                                v = ta + np.sqrt(aa)
                                if v < best:
                                    best = v
                            k2 = (k + 1) & 7
                            rb, cb = r + dr[k2], c + dc[k2]
                            if rb < 0 or cb < 0 or rb >= H or cb >= W or not mask[rb, cb]:
                                continue
                            tb = float(dist[rb, cb])
                            if tb == np.inf or min(ta, tb) >= best:
                                continue
                            # The least of ta + l (tb - ta) + |a + l (b - a)|
                            # over the far edge of the triangle, 0 < l < 1.
                            ex, ey = dc[k2] * h - ax, dr[k2] * h - ay
                            ez = float(z[rb, cb]) - zp - az
                            ee = ex * ex + ey * ey + ez * ez
                            dt = tb - ta
                            if dt * dt >= ee:
                                continue
                            ae = ax * ex + ay * ey + az * ez
                            p2 = max(aa - ae * ae / ee, 0.0)
                            l = -dt * np.sqrt(p2 / (ee * (ee - dt * dt))) - ae / ee
                            if l <= 0.0 or l >= 1.0:
                                continue
                            v = ta + l * dt + np.sqrt(max(aa + 2 * l * ae + l * l * ee, 0.0))
                            if v < best:
                                best = v
                        if best < old:
                            dist[r, c] = best
                            if old - best > tol:
                                n_changed += 1
                                for rn in range(max(0, r - 1), min(H, r + 2)):
                                    todo[rn, b] = True
                                    if c == c0 and b > 0:
                                        todo[rn, b - 1] = True
                                    if c == c1 - 1 and b < n_blocks - 1:
                                        todo[rn, b + 1] = True
            return n_changed

        _kernel = _sweep
    return _kernel


_RING = ((0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1))


def _numpy_solve(dist, z, h, mask, tol):
    """The sweep's fixed point without numba: every pixel next to a change
    is recomputed from its eight neighbours, all at once, until none drops."""
    H, W = dist.shape
    t = np.pad(dist.astype(np.float64), 1, constant_values=np.inf).ravel()
    zz = np.pad(z.astype(np.float64), 1).ravel()
    ok = np.pad(mask, 1).ravel()
    stride = W + 2
    off = np.array([dr * stride + dc for dr, dc in _RING])
    t[~ok] = np.inf

    def around(idx):
        near = np.zeros(t.size, dtype=bool)
        for o in off:
            near[idx + o] = True
        near &= ok
        near &= t > 0.0
        return np.flatnonzero(near)

    active = around(np.flatnonzero(np.isfinite(t)))
    with np.errstate(invalid="ignore", divide="ignore"):
        while active.size:
            old = t[active]
            best = old.copy()
            zp = zz[active]
            for k in range(8):
                (ra, ca), (rb, cb) = _RING[k], _RING[(k + 1) & 7]
                ia, ib = active + off[k], active + off[(k + 1) & 7]
                ta, tb = t[ia], t[ib]
                ax, ay, az = ca * h, ra * h, zz[ia] - zp
                aa = ax * ax + ay * ay + az * az
                np.fmin(best, ta + np.sqrt(aa), out=best)
                ex, ey, ez = (cb - ca) * h, (rb - ra) * h, zz[ib] - zp - az
                ee = ex * ex + ey * ey + ez * ez
                dt = tb - ta
                ae = ax * ex + ay * ey + az * ez
                p2 = np.maximum(aa - ae * ae / ee, 0.0)
                l = -dt * np.sqrt(p2 / (ee * (ee - dt * dt))) - ae / ee
                v = ta + l * dt + np.sqrt(np.maximum(aa + 2 * l * ae + l * l * ee, 0.0))
                np.fmin(best, np.where((l > 0.0) & (l < 1.0), v, np.inf), out=best)
            t[active] = best
            active = around(active[old - best > tol])
    dist[...] = t.reshape(H + 2, W + 2)[1:-1, 1:-1]
    dist[~mask] = np.inf


def surface_distance(z_mm, px_mm, mask, start, tol=SOLVER_TOL_MM, tick=None):
    """Each pixel's shortest distance along the surface z_mm to the start
    pixels, never leaving mask.

    z_mm  : 2-D surface heights, mm.
    px_mm : pixel size, mm.
    mask  : bool, the pixels the way may pass.
    start : 2-D, the known distances (mm) of the start pixels, inf elsewhere.
    tick  : called without arguments now and then, and may raise to cancel.

    The surface is the eight triangles each pixel forms with its neighbours.
    A pixel's distance is the least, over those triangles, of the distance
    interpolated along the far edge plus the straight line across the
    triangle (Hopf-Lax update). Sweeping the image in four alternating
    directions carries the distances outward; only blocks next to a change
    are visited again. The result is never shorter than the true distance,
    and exceeds it mainly on very steep ground, obliquely to the slope.

    Returns a float32 array, inf where no start pixel can be reached.
    """
    dist = np.where(mask, start, np.inf).astype(np.float32)
    kernel = _get_kernel() if USE_NUMBA else False
    if not kernel:
        _numpy_solve(dist, z_mm, px_mm, mask, tol)
        return dist
    H, W = dist.shape
    z = z_mm.astype(np.float32, copy=False)
    n_blocks = (W + _BLOCK - 1) // _BLOCK
    todo = np.zeros((H, n_blocks), dtype=bool)
    rows, cols = np.nonzero(np.isfinite(dist))
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            todo[np.clip(rows + dr, 0, H - 1), np.clip(cols + dc, 0, W - 1) // _BLOCK] = True
    i = 0
    while todo.any():
        kernel(dist, z, float(px_mm), mask, todo, _BLOCK,
               i % 4 in (0, 1), i % 4 in (0, 3), float(tol))
        if tick is not None:
            tick()
        i += 1
    return dist


def _line_start(field, z_mm, px_mm, mask, levels):
    """Start distances for surface_distance from iso-lines of field: the
    pixels beside such a line, each at its surface distance to the line.

    levels(field) gives, per pixel, the nearest traced level at or above its
    value and the nearest at or below it (+-inf for none). On each of a
    pixel's four edges the line's crossing is placed by linear interpolation,
    as find_contours does; where two neighbouring edges are crossed by the
    same level, the line runs between the two crossings and the pixel's
    distance is that to the segment joining them. Computed in row bands.
    """
    H, W = field.shape
    out = np.empty((H, W), dtype=np.float32)
    for r0 in range(0, H, 256):
        r1 = min(H, r0 + 256)
        lo, hi = max(0, r0 - 1), min(H, r1 + 1)
        out[r0:r1] = _line_start_band(field[lo:hi], z_mm[lo:hi], px_mm, mask[lo:hi],
                                      levels)[r0 - lo:r1 - lo]
    return out


def _line_start_band(field, z_mm, px_mm, mask, levels):
    """_line_start of one band of rows."""
    H, W = field.shape
    f = np.pad(np.where(mask, field, np.nan).astype(np.float64), 1, constant_values=np.nan)
    z = np.pad(z_mm.astype(np.float64), 1)
    fp, zp = f[1:-1, 1:-1], z[1:-1, 1:-1]
    above, below = levels(fp)
    out = np.full((H, W), np.inf)
    with np.errstate(invalid="ignore", divide="ignore"):
        for level, sign in ((above, 1.0), (below, -1.0)):
            cross = []          # per edge: share of the edge, height change to the crossing
            for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                sl = np.s_[1 + dr:H + 1 + dr, 1 + dc:W + 1 + dc]
                gap = np.abs(level - fp)
                rise = sign * (f[sl] - fp)
                t = np.where((rise >= gap) & np.isfinite(gap),
                             np.where(rise > 0, gap / rise, 0.0), np.nan)
                dz = t * (z[sl] - zp)
                cross.append((t * px_mm, dz))
                np.fmin(out, np.sqrt((t * px_mm) ** 2 + dz ** 2), out=out)
            for k in range(4):
                (a, za), (b, zb) = cross[k], cross[(k + 1) % 4]
                # From the origin to the segment (a, 0, za) - (0, b, zb).
                ee = a * a + b * b + (zb - za) ** 2
                l = np.clip((a * a - za * (zb - za)) / ee, 0.0, 1.0)
                np.fmin(out, np.sqrt(((1 - l) * a) ** 2 + (l * b) ** 2
                                     + (za + l * (zb - za)) ** 2), out=out)
    return out


# ── Region and rings ──────────────────────────────────────────────────────

def _region_edge(mask):
    """The pixels of mask on its edge: next to a pixel outside it, or to the
    canvas's own edge."""
    m = np.pad(mask, 1)
    return mask & ~(m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:])


def start_distance(z_mm, px_mm, region, start_depth_mm=None, tick=None):
    """The signed surface distance field whose iso-lines are the rings.

    start_depth_mm None: every pixel's distance to the region's edge (holes
    and canvas edge included). Otherwise the distance to the iso-line of
    z_mm at that depth, positive on its deeper side and negative on its
    shallower side; a connected part of the region the line doesn't cross
    is measured from its own edge.

    Returns (field, from_edge, crossed): float32 with NaN outside the
    region, the parts measured from their edge, and whether the depth line
    crosses the region anywhere.
    """
    from scipy.ndimage import label
    edge = _region_edge(region)
    if start_depth_mm is None:
        start = np.where(edge, np.float32(0.0), np.float32(np.inf))
        from_edge, crossed = region, False
    else:
        start = _line_start(
            z_mm, z_mm, px_mm, region,
            lambda f: (np.where(f <= start_depth_mm, start_depth_mm, np.inf),
                       np.where(f > start_depth_mm, start_depth_mm, -np.inf)))
        parts, n = label(region, structure=_EIGHT)
        has_line = np.zeros(n + 1, dtype=bool)
        has_line[parts[np.isfinite(start)]] = True
        from_edge = region & ~has_line[parts]
        crossed = bool(has_line[1:].any())
        start[from_edge & edge] = 0.0
    field = surface_distance(z_mm, px_mm, region, start, tick=tick)
    if start_depth_mm is not None:
        field[(z_mm <= start_depth_mm) & ~from_edge] *= -1.0
    field[~region] = np.nan
    return field, from_edge, crossed


class _Rings:
    """Traced rings: pieces (N, 2) (row, col), ring number (signed: 0 is the
    start curve), and whether each is closed (its first point repeated)."""
    def __init__(self):
        self.pieces, self.number, self.closed = [], [], []

    def add(self, pieces, number, reverse):
        for c in pieces:
            # A vertex exactly on a pixel comes out once per adjoining edge.
            keep = np.ones(len(c), dtype=bool)
            keep[1:] = np.any(np.abs(np.diff(c, axis=0)) > 1e-9, axis=1)
            closed = bool(np.all(c[0] == c[-1]))
            c = c[keep]
            if len(c) < (4 if closed else 2):
                continue
            self.pieces.append(c[::-1] if reverse else c)
            self.number.append(number)
            self.closed.append(closed)


def trace_rings(field, from_edge, step_mm, z_mm, start_depth_mm=None,
                cut_direction="Climb", tick=None):
    """The start curve and every ring step_mm further along the surface.

    find_contours runs with larger values on its right. Rings are cut from
    the start curve outward, so what is uncut lies on the side of the larger
    distance: on the right for Climb, as it comes, on the left for
    Conventional. On the shallower side of a depth contour the field is
    negative and the sense is the opposite.
    """
    from skimage.measure import find_contours
    rings = _Rings()
    conventional = cut_direction == "Conventional"
    if from_edge.any():
        # Through the centres of the region's edge pixels: they hold 0, and
        # what is outside them -1.
        base = np.pad(np.where(from_edge, field, np.float32(-1.0)), 1, constant_values=-1.0)
        rings.add([c - 1.0 for c in find_contours(base, -1e-6)], 0, conventional)
        del base
    if start_depth_mm is not None:
        line = np.where(np.isnan(field) | from_edge, np.float32(np.nan), z_mm)
        rings.add(find_contours(line, start_depth_mm), 0, conventional)
        del line
    for sign in (1.0, -1.0):
        side = sign * field
        high = np.where(np.isnan(side), np.float32(-np.inf), side)
        row_max, col_max = high.max(axis=1), high.max(axis=0)
        del high
        top = float(row_max.max())
        k = 1
        while k * step_mm < top:
            level = k * step_mm
            rows = np.flatnonzero(row_max >= level)
            cols = np.flatnonzero(col_max >= level)
            r0, c0 = max(rows[0] - 1, 0), max(cols[0] - 1, 0)
            window = side[r0:rows[-1] + 2, c0:cols[-1] + 2]
            if min(window.shape) >= 2:
                rings.add([c + (r0, c0) for c in find_contours(window, level)],
                          int(sign) * k, conventional)
            k += 1
            if tick is not None:
                tick()
    return rings


def _center_lines(strip, keep, tick=None, smooth=3):
    """One walk (N, 2) (row, col) per connected piece of the mask strip along
    its middle, smoothed smooth times, for the pieces keep(box, piece mask)
    accepts."""
    from scipy.ndimage import find_objects, label
    from skimage.morphology import skeletonize
    parts, _ = label(strip, structure=_EIGHT)
    H, W = strip.shape
    walks = []
    for i, box in enumerate(find_objects(parts), start=1):
        if tick is not None and i % 200 == 0:
            tick()
        part = parts[box] == i
        if not keep(box, part):
            continue
        offset = (box[0].start - 1, box[1].start - 1)
        walks.extend(np.clip(w + offset, 0, (H - 1, W - 1))
                     for w in _spine_walks(skeletonize(np.pad(part, 1)),
                                           smooth_iters=smooth))
    return walks


def ring_distance(field, from_edge, step_mm, z_mm, px_mm, region, tick=None):
    """Each pixel's surface distance to the nearest ring (inf outside the
    region)."""
    def levels(f):
        k = f / step_mm
        return np.ceil(k) * step_mm, np.floor(k) * step_mm

    start = _line_start(field, z_mm, px_mm, region, levels)
    start[from_edge & (field == 0.0)] = 0.0
    return surface_distance(z_mm, px_mm, region, start, tick=tick)


def uncovered_ridges(near, step_mm, px_mm, region, tick=None):
    """Centre lines of the strips farther than half a step from every ring
    (near: ring_distance): where rings from different sides meet, and between
    the last ring and the region's edge."""
    tol = max(0.1 * step_mm, 0.25 * px_mm)

    def keep(box, part):
        # A stray pixel between two rings on a wall isn't worth a plunge.
        return part.sum() >= 3 or near[box][part].max() >= 0.75 * step_mm
    return _center_lines(region & (near > 0.5 * step_mm + tol), keep, tick)


def _crease_pixels(z_mm, px_mm, step_mm, min_sag_mm):
    """Pixels on the bottom line of a crease of the tool-centre surface.

    Along each of the four pixel directions, the sag is how far a pixel lies
    below the chord joining the surface half a step-over (in XY) to either
    side, measured square to the surface. In a crease it is largest at the
    bottom; a pixel counts where its largest sag exceeds min_sag_mm and
    neither neighbour in that direction sags more."""
    H, W = z_mm.shape
    m = max(1, int(round(0.5 * step_mm / px_mm)))
    directions = ((0, 1), (1, 0), (1, 1), (1, -1))
    out = np.zeros((H, W), dtype=bool)
    for r0 in range(0, H, 256):
        r1 = min(H, r0 + 256)
        # The band with the rows its chords and its neighbours' reach.
        z = z_mm[np.clip(np.arange(r0 - m - 1, r1 + m + 1), 0, H - 1)]
        z = np.pad(z, ((0, 0), (m + 1, m + 1)), mode="edge").astype(np.float32)
        h, w = r1 - r0 + 2, W + 2           # the band and a pixel around it
        most = np.zeros((h, w), dtype=np.float32)
        along = np.zeros((h, w), dtype=np.int8)
        for i, (dr, dc) in enumerate(directions):
            k = m if dr == 0 or dc == 0 else max(1, int(round(m / 2 ** 0.5)))
            half = k * px_mm * np.hypot(dr, dc)
            at = lambda q: z[m + q * dr:m + q * dr + h, m + q * dc:m + q * dc + w]
            a, b = at(k), at(-k)
            sag = (at(0) - 0.5 * (a + b)) / (1.0 + ((a - b) / (2 * half)) ** 2) ** 1.5
            more = sag > most
            most[more] = sag[more]
            along[more] = i
        mid, way = most[1:-1, 1:-1], along[1:-1, 1:-1]
        for i, (dr, dc) in enumerate(directions):
            out[r0:r1] |= ((way == i) & (mid > min_sag_mm)
                           & (mid >= most[1 + dr:h - 1 + dr, 1 + dc:w - 1 + dc])
                           & (mid >= most[1 - dr:h - 1 - dr, 1 - dc:w - 1 - dc]))
    return out


def crease_lines(z_mm, px_mm, step_mm, radius_mm, near, region, tick=None):
    """Lines along the creases of the tool-centre surface that the rings miss.

    In a valley sharper than the tool, or at the foot of a wall, the tool
    touches both sides at once, and only from the bottom of the crease does
    it finish what lies between. A ring passing beside it leaves the crease's
    sag there, whatever the ring spacing. A crease counts where that is over
    twice the cusp between two rings on a plane, and gets a pass along its
    whole length where any of it is over a quarter step from the rings."""
    from scipy.ndimage import binary_closing
    r = max(radius_mm, 0.5 * step_mm)
    cusp = r - np.sqrt(r * r - 0.25 * step_mm ** 2)
    pixels = region & _crease_pixels(z_mm, px_mm, step_mm, 2.0 * cusp)
    pixels = binary_closing(np.pad(pixels, 1), structure=_EIGHT)[1:-1, 1:-1] & region
    min_px = max(3.0, step_mm / px_mm)

    def keep(box, part):
        return max(part.shape) >= min_px and near[box][part].max() > 0.25 * step_mm
    # Not smoothed: half a pixel up a steep flank is far above the bottom.
    return _center_lines(pixels, keep, tick, smooth=0)


def _surface_points(c, z_mm, px_per_mm, H, ox, oy):
    """Pixel polyline c as (x, y, z) mm on the surface."""
    from scipy.ndimage import map_coordinates
    z = map_coordinates(z_mm, c.T, order=1, mode="nearest", output=np.float64)
    return np.column_stack([c[:, 1] / px_per_mm - ox,
                            (H - 1 - c[:, 0]) / px_per_mm - oy, -z])


def _ring_parents(points, number, n_rings, step_mm):
    """Which pieces must be cut before which. A ring's pieces wait for those
    pieces of the ring before it (one step nearer the start curve) that lie
    nearest to one of their points; a ridge or crease
    pass (from index n_rings on) for the rings beside it."""
    from scipy.spatial import cKDTree
    parents = [[] for _ in points]
    by_number = {}
    for i in range(n_rings):
        by_number.setdefault(number[i], []).append(i)

    def tree_of(pieces):
        owner = np.repeat(pieces, [len(points[i]) for i in pieces])
        return cKDTree(np.vstack([points[i] for i in pieces])), owner

    for sign in (1, -1):
        k = sign
        prev = tree_of(by_number[0]) if 0 in by_number and k in by_number else None
        while k in by_number:
            if prev is not None:
                tree, owner = prev
                for i in by_number[k]:
                    _, j = tree.query(points[i])
                    parents[i] = np.unique(owner[j]).tolist()
            prev = tree_of(by_number[k]) if k + sign in by_number else None
            k += sign
    if len(points) > n_rings and n_rings:
        tree, owner = tree_of(list(range(n_rings)))
        for i in range(n_rings, len(points)):
            d, j = tree.query(points[i], k=min(8, tree.n),
                              distance_upper_bound=2.0 * step_mm)
            parents[i] = np.unique(owner[j[np.isfinite(d)]]).tolist()
    return parents


def _step_down_excess_mm(segments, previous_result, shape, px_per_mm, ox, oy,
                         max_depth, radius_mm):
    """The deepest material the path cuts in one pass: path depth minus the
    deepest the stock is already cleared within half the tool radius, so a
    thin skin left on a steep wall doesn't count with the wall's height."""
    H, W = shape
    pts = np.vstack([np.asarray(s) for s in segments])
    depth = -pts[:, 2]
    if previous_result is not None:
        from scipy.ndimage import maximum_filter
        size = 2 * max(1, int(round(0.5 * radius_mm * px_per_mm))) + 1
        cleared = maximum_filter(previous_result, size=size)
        r = np.clip(np.rint(H - 1 - (pts[:, 1] + oy) * px_per_mm), 0, H - 1).astype(np.intp)
        c = np.clip(np.rint((pts[:, 0] + ox) * px_per_mm), 0, W - 1).astype(np.intp)
        depth = depth - cleared[r, c] * max_depth
    return float(depth.max())


# ── The step ──────────────────────────────────────────────────────────────

def scallop_region(center_depth, gate, z_range, n_grey_levels):
    """The tool-centre pixels a Scallop step covers: inside the Process
    Region gate (None: everywhere) and deeper than the Z range's min."""
    region = np.ones(center_depth.shape, dtype=bool) if gate is None else gate > 0
    if z_range[0] > 0.0:
        region = region & (center_depth > z_range[0] + 0.5 / (n_grey_levels - 1))
    return region


def compute_scallop_toolpath(
    depth_map, n_grey_levels, tool, step_mm, max_depth, width_mm, height_mm,
    start_depth_mm=None,
    origin="Bottom-Left",
    feed_rate=800.0,
    work_surface_tol=0.0,
    previous_result=None,
    prior_reference=None,
    subtract_unaccessible=False,
    cut_direction="Climb",
    max_step_down_mm=None,
    extra_offset_mm=0.0,
    avoid_air=False,
    z_safe=5.0,
    feed_rapid=3000.0,
    progress=None,
    erosion_cache=None,
    erosion_cache_key=None,
    z_range=(0.0, 1.0),
):
    """Compute a finishing path of rings step_mm apart along the surface.

    Everything is cut in one pass at full depth. Parameters are those of
    compute_raster_toolpath (Process Region: work_surface_tol,
    prior_reference, subtract_unaccessible; z_range) and
    compute_contour_toolpath, except:

    step_mm          : distance between rings, measured along the
                       tool-centre surface.
    start_depth_mm   : None starts the rings at the region's edge and works
                       inward; a depth starts them at that depth's contour
                       and works uphill and downhill from it.
    max_step_down_mm : only checked: cutting deeper than this into remaining
                       material adds a warning. None or <= 0: no check.
    """
    if progress is None:
        progress = lambda pct, msg: None
    if not step_mm > 0.0:
        raise ValueError("Step-over must be greater than 0.")
    z_lo, z_hi = check_z_range(z_range)
    warnings = []

    # ── Stage 0 · Square pixels ───────────────────────────────────────────
    H, W = depth_map.shape
    px_x, px_y = W / width_mm, H / height_mm
    if px_x != px_y:
        from scipy.ndimage import zoom
        px_per_mm = max(px_x, px_y)
        factors = (px_per_mm / px_y, px_per_mm / px_x)
        progress(0, "Resampling depth map to square pixels…")
        depth_map, previous_result, prior_reference = (
            None if a is None else zoom(a, factors, order=1).astype(np.float32)
            for a in (depth_map, previous_result, prior_reference))
        H, W = depth_map.shape
    else:
        px_per_mm = px_x
    px_mm = 1.0 / px_per_mm
    W_mm, H_mm = (W - 1) / px_per_mm, (H - 1) / px_per_mm
    ox = {"Bottom-Right": W_mm, "Top-Right": W_mm, "Center": W_mm / 2}.get(origin, 0)
    oy = {"Top-Left": H_mm, "Top-Right": H_mm, "Center": H_mm / 2}.get(origin, 0)

    # ── Stages 1–2 · Tool-centre surface and region (0–36 %) ──────────────
    center_depth, accessible, kernel, footprint, _ = level_clearing_surface(
        depth_map, tool, px_per_mm, max_depth, extra_offset_mm,
        erosion_cache, erosion_cache_key, progress)
    gate = None
    if work_surface_tol > 0.0:
        residual = (np.clip(depth_map - prior_reference, 0.0, 1.0)
                    if prior_reference is not None else depth_map)
        gate = compute_raster_gate_mask(
            residual, work_surface_tol, prior_reference, subtract_unaccessible,
            unit_map.decode(accessible) if subtract_unaccessible else None, footprint)
        del residual
    region = scallop_region(center_depth, gate, (z_lo, z_hi), n_grey_levels)
    del gate
    if z_hi < 1.0:
        # New arrays: the cached surfaces stay uncapped for other steps.
        center_depth = np.minimum(center_depth, z_hi)
        accessible = np.minimum(accessible, unit_map.encode(np.float32(z_hi)))
    z_mm = (center_depth * max_depth).astype(np.float32)

    if step_mm < 2.0 * px_mm:
        warnings.append(
            f"The step-over ({step_mm:.3g} mm) is less than two pixels "
            f"({px_mm:.3g} mm each): the rings follow the pixel grid. Use a "
            f"higher canvas resolution or a larger step-over.")

    rings, ridges, creases = _Rings(), [], []
    start_level = None
    if region.any():
        # ── Stage 3 · Distance along the surface (36–50 %) ────────────────
        progress(36, "Measuring distances along the surface…")
        # Without a message: only so that a cancel takes effect.
        tick = lambda: progress(36, "")
        if start_depth_mm is not None:
            start_level = _contour_threshold(start_depth_mm / max_depth,
                                             n_grey_levels) * max_depth
        field, from_edge, crossed = start_distance(z_mm, px_mm, region, start_level, tick)
        if start_depth_mm is not None and not crossed:
            warnings.append(
                f"The start depth ({start_depth_mm:.3g} mm) has no contour in the "
                f"processed region: the rings start at the region's edge instead.")

        # ── Stage 4 · Rings (50–58 %) ─────────────────────────────────────
        progress(50, "Tracing rings…")
        rings = trace_rings(field, from_edge, step_mm, z_mm, start_level, cut_direction,
                            lambda: progress(50, ""))

        # ── Stage 5 · Gaps between rings, and creases (58–62 %) ───────────
        progress(58, "Filling gaps where rings meet…")
        tick = lambda: progress(58, "")
        near = ring_distance(field, from_edge, step_mm, z_mm, px_mm, region, tick)
        del field
        ridges = uncovered_ridges(near, step_mm, px_mm, region, tick)
        progress(60, "Following creases…")
        creases = crease_lines(z_mm, px_mm, step_mm, tool.diameter_mm / 2, near, region,
                               lambda: progress(60, ""))
        del near

    # ── Stage 6 · Air pruning and ordering (62–75 %) ──────────────────────
    n_rings = len(rings.pieces)
    points = [_surface_points(c, z_mm, px_per_mm, H, ox, oy)
              for c in rings.pieces + ridges + creases]
    progress(62, f"{n_rings} ring piece(s), {len(ridges)} ridge and "
                 f"{len(creases)} crease pass(es).")
    parents = _ring_parents(points, rings.number, n_rings, step_mm)
    nodes = list(range(len(points)))
    air_pruned_mm = 0.0
    if avoid_air and points:
        progress(64, "Removing air-cutting portions…")
        free = tolerate_path_offsets(
            compute_air_free_depth(previous_result, kernel, footprint, (H, W)))
        points, nodes, air_pruned_mm = prune_air_segments(
            points, free, px_per_mm, H, ox, oy, max_depth, 1.0 / (n_grey_levels - 1),
            lambda depth: _retract_breakeven_mm(feed_rate, feed_rapid, z_safe, depth),
            parent_ids=nodes)
        del free
        points = [np.asarray(p, dtype=np.float64) for p in points]
    closed = [n < n_rings and rings.closed[n] and np.array_equal(p[0], p[-1])
              for p, n in zip(points, nodes)]
    # A closed ring without its repeated point, so that it can start anywhere.
    points = [p[:-1] if c else p for p, c in zip(points, closed)]
    order, _ = _order_by_precedence(
        [p[:, :2] for p in points], nodes, parents, (0.0, 0.0), closed=closed,
        allow_flip=cut_direction not in ("Climb", "Conventional"),
        progress=progress, progress_lo=65, progress_hi=75, what="rings")
    cuts = []
    for i, flip, start in order:
        p = points[i][::-1] if flip else points[i]
        if closed[i]:
            if cuts:
                # The point nearest the previous ring's end.
                start = int(np.argmin(np.sum((p - cuts[-1][-1]) ** 2, axis=1)))
            p = np.vstack([p[start:], p[:start + 1]])
        cuts.append(p)
    del points

    # ── Stage 7 · Links and simplification (75–82 %) ──────────────────────
    progress(75, "Linking rings…")
    z_tol = min(max_depth / (n_grey_levels - 1), SIMPLIFY_Z_TOL_MM)
    segments, n_links = [], 0
    for i, p in enumerate(cuts):
        if i % 200 == 0:
            progress(75 + 7 * i / len(cuts), "")
        if i:
            a, b = cuts[i - 1][-1], p[0]
            gap = float(np.hypot(*(b - a)[:2]))
            if 0.0 < gap < tool.diameter_mm:
                (ra, ca), (rb, cb) = (
                    (int(round(H - 1 - (q[1] + oy) * px_per_mm)),
                     int(round((q[0] + ox) * px_per_mm))) for q in (a, b))
                # Along the surface at its own depth: no ceiling.
                way = _geodesic_link(ra, ca, rb, cb, 1.0, center_depth, H, W,
                                     px_per_mm, px_per_mm, max_depth)[1:-1]
                link = [a] + [(c / px_per_mm - ox, (H - 1 - r) / px_per_mm - oy,
                               -float(z_mm[r, c])) for r, c in way] + [b]
                segments.append(simplify_line([tuple(map(float, q)) for q in link],
                                              SIMPLIFY_TOL_PX * px_mm, z_tol))
                n_links += 1
        segments.append(simplify_line([tuple(q) for q in p.tolist()],
                                      SIMPLIFY_TOL_PX * px_mm, z_tol))
    del cuts

    if max_step_down_mm is not None and max_step_down_mm > 0.0 and segments:
        excess = _step_down_excess_mm(segments, previous_result, (H, W), px_per_mm,
                                      ox, oy, max_depth, tool.diameter_mm / 2)
        if excess > max_step_down_mm + max_depth / (n_grey_levels - 1):
            warnings.append(
                f"Scallop cuts to full depth in one pass and meets up to "
                f"{excess:.2f} mm of remaining material, more than Max step-down "
                f"({max_step_down_mm:.2f} mm). Remove more of it in an earlier step.")

    # ── Stage 8 · Result (82–100 %) ───────────────────────────────────────
    progress(82, "Simulating tool-swept removal surface…")
    removed = simulate_toolpath_result(
        ToolPath(segments=segments), (H, W), px_per_mm, px_per_mm, ox, oy,
        max_depth, kernel, footprint)
    result = np.maximum(
        removed, previous_result if previous_result is not None else 0.0).astype(np.float32)
    toolpath = ToolPath(
        segments=segments, result=result, accessible=accessible,
        metadata={'algorithm': 'Scallop', 'profile': tool.profile,
                  'radius_mm': tool.diameter_mm / 2, 'max_depth': max_depth,
                  'step_mm': step_mm, 'start_depth_mm': start_depth_mm,
                  'z_range': (z_lo, z_hi), 'max_step_down_mm': max_step_down_mm,
                  'extra_offset_mm': extra_offset_mm, 'air_pruned_mm': air_pruned_mm,
                  'n_rings': n_rings, 'n_ridges': len(ridges), 'n_creases': len(creases), 'n_links': n_links,
                  'width_mm': width_mm, 'height_mm': height_mm,
                  'rdp_tolerance': SIMPLIFY_TOL_PX * px_mm, 'rdp_z_tolerance': z_tol,
                  'warnings': warnings})
    progress(100, "Scallop tool path computation complete!")
    return toolpath
