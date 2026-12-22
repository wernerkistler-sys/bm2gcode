"""Plain assert-based tests for undercut planning: tool kernels (undercut.py),
mesh dexels (stl_mesh.py), gap compositing (layers.py) and the Undercut
toolpath itself.

Run with: python tests/test_undercut.py
"""
import math
import os
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from layers import (Layer, Gaps, composite, composite_gaps, overhang_masks, pad_gaps,
                    to_depth)
from stl_mesh import (load_stl, generate_dexels, generate_heightmap, mesh_z_bounds,
                      normalize_and_orient)
from tool import Tool, undercut_geometry_error
from undercut import (build_undercut_kernels, compute_undercut_toolpath,
                      NECK, _GapPicker, _Level, _disk_dilation, _floor_ceil_at, _open_to_sky, _head_profile, _resample_gaps, prepare_gaps)

FAILURES = []


def check(name, cond):
    if cond:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name}")
        FAILURES.append(name)


def lollipop(d=6.0, neck=3.0, **kw):
    return Tool("Lollipop", d, neck_diameter_mm=neck, **kw)


# --------------------------------------------------------------------------
# Inverted truncated cone standing on a plate: radius RB at the plate, RT at
# the top, so the flank overhangs the plate by RT - RB all around.
# --------------------------------------------------------------------------
SIZE_MM, PX = 60.0, 4.0
RB, RT, HC = 8.0, 12.0, 6.0          # max_depth = HC: plate top at full depth
N_PX = int(SIZE_MM * PX)
AXIS = ((N_PX - 1) / 2.0 / PX, (N_PX - 1) / 2.0 / PX)   # (x, y) mm, pixel-centred


def cone_fixture():
    """(depth_map, gaps) of the cone on the canvas grid, analytic."""
    rows, cols = np.mgrid[0:N_PX, 0:N_PX]
    x = cols / PX
    y = (N_PX - 1 - rows) / PX
    r = np.hypot(x - AXIS[0], y - AXIS[1])
    depth = np.where(r < RT, 0.0, 1.0).astype(np.float32)
    under = (r > RB) & (r < RT)
    pix = np.flatnonzero(under.ravel())
    ceil = 1.0 - (r.ravel()[pix] - RB) / (RT - RB)
    return depth, Gaps.from_lists((N_PX, N_PX), pix, ceil, np.ones(pix.size))


def cone_solid(xs, ys, zs):
    """True where (x, y, z mm; z = 0 at the cone top) is inside cone or plate."""
    r = np.hypot(xs - AXIS[0], ys - AXIS[1])
    zr = zs + HC                                   # height above the plate
    in_cone = (zr >= 0) & (zs <= 0) & (r <= RB + (RT - RB) * zr / HC)
    return (zr < 0) | in_cone


def tool_sample_points(tool, shrink):
    """Surface sample points of an undercut tool's head and neck, relative to
    the tip, pulled *shrink* mm inward (the check's tolerance)."""
    R = tool.diameter_mm / 2.0
    rn = tool.neck_diameter_mm / 2.0
    radii = np.linspace(0.0, R, 49)
    lo, hi = _head_profile(tool, radii)
    prof = []                                   # (r, h) outline points
    prof += [(r, l + shrink) for r, l in zip(radii, lo) if r <= R - shrink]
    prof += [(r, h - shrink) for r, h in zip(radii, hi) if rn <= r <= R - shrink]
    for h in np.linspace(lo[-1], hi[-1], 9):    # rim
        prof.append((R - shrink, h))
    top_neck = float(np.interp(rn, radii, hi))
    for h in np.linspace(top_neck, top_neck + 20.0, 41):
        prof.append((rn - shrink, h))
    pts = []
    for r, h in prof:
        if h > hi.max() + 25 or r < 0:
            continue
        for az in np.linspace(0, 2 * math.pi, 36, endpoint=False):
            pts.append((r * math.cos(az), r * math.sin(az), h))
    return np.array(pts)


def collisions(tp, tool, shrink, dz=0.0, solid=cone_solid):
    """Path points at which the sampled tool (its tip *dz* mm below the
    path's tip) intersects *solid*."""
    body = tool_sample_points(tool, shrink)
    hits = 0
    for seg in tp.segments:
        for x, y, z in seg:
            hits += int(solid(body[:, 0] + x, body[:, 1] + y,
                              body[:, 2] + z + dz).any())
    return hits


def cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def plunge_ok(x, y, z, tool, shrink):
    """A vertical plunge from above to (x, y, z) misses the cone (sampled)."""
    body = tool_sample_points(tool, shrink)
    for zz in np.linspace(z, 2.0, 30):
        if cone_solid(body[:, 0] + x, body[:, 1] + y, body[:, 2] + zz).any():
            return False
    return True


# --------------------------------------------------------------------------
# Tool geometry validation
# --------------------------------------------------------------------------
print("undercut tool validation")
check("valid lollipop", undercut_geometry_error(lollipop()) is None)
check("neck must be thinner than the head",
      undercut_geometry_error(lollipop(neck=6.0)) is not None)
check("wider shank needs a neck length",
      undercut_geometry_error(lollipop(shank_diameter_mm=6.0)) is not None)
check("T-Slot needs a head height",
      undercut_geometry_error(Tool("T-Slot", 10.0, neck_diameter_mm=4.0)) is not None)
check("Dovetail head must not be narrower than the neck at its top",
      undercut_geometry_error(Tool("Dovetail", 10.0, neck_diameter_mm=6.0,
                                   head_height_mm=5.0, dovetail_angle_deg=45.0))
      is not None)
check("non-undercut profiles are not validated",
      undercut_geometry_error(Tool("Ball", 6.0)) is None)


# --------------------------------------------------------------------------
# Kernels: lo/hi at known radii, neck sentinel, allowance
# --------------------------------------------------------------------------
print("undercut kernels")
md = 10.0
lo, hi, fp = build_undercut_kernels(lollipop(), 10.0, md)
c = lo.shape[0] // 2
check("lollipop tip: lo = 0", abs(lo[c, c]) < 1e-12)
check("lollipop over the neck: hi = NECK", hi[c, c] == NECK and hi[c, c + 15] == NECK)
r_mm = 2.0                                  # 20 px, between neck (1.5) and R (3)
check("lollipop lo/hi at r = 2 mm",
      abs(lo[c, c + 20] - (3 - math.sqrt(5)) / md) < 1e-9
      and abs(hi[c, c + 20] - (3 + math.sqrt(5)) / md) < 1e-9)
check("lollipop rim: lo = hi = R", abs(lo[c, c + 30] - 0.3) < 1e-9
      and abs(hi[c, c + 30] - 0.3) < 1e-9)

lo, hi, fp = build_undercut_kernels(Tool("T-Slot", 10.0, neck_diameter_mm=4.0,
                                         head_height_mm=2.0), 10.0, md)
c = lo.shape[0] // 2
check("T-Slot: flat underside, top at head height outside the neck",
      np.all(lo[fp] == 0.0) and abs(hi[c, c + 40] - 0.2) < 1e-12 and hi[c, c + 10] == NECK)

lo, hi, fp = build_undercut_kernels(Tool("Dovetail", 10.0, neck_diameter_mm=4.0,
                                         head_height_mm=2.0, dovetail_angle_deg=45.0),
                                    10.0, md)
c = lo.shape[0] // 2
check("Dovetail flank: hi = (R - r) tan a, capped at the head height",
      abs(hi[c, c + 40] - 0.1) < 1e-9 and abs(hi[c, c + 25] - 0.2) < 1e-9)

lo0, hi0, fp0 = build_undercut_kernels(lollipop(), 10.0, md)
lo1, hi1, fp1 = build_undercut_kernels(lollipop(), 10.0, md, allowance_mm=0.5)
c0, c1 = lo0.shape[0] // 2, lo1.shape[0] // 2
check("allowance grows the footprint by its radius",
      lo1.shape[0] == lo0.shape[0] + 10 and fp1[c1, c1 + 35] and fp0[c0, c0 + 30])
check("allowance lowers the underside by its radius at the tip",
      abs(lo1[c1, c1] - (-0.05)) < 1e-9)
# Lollipop grown by a: a sphere of R + a about the same centre (R above the
# tip), on a neck a wider.
check("allowance: underside and top follow the sphere of R + a",
      abs(lo1[c1, c1 + 25] - (3 - math.sqrt(3.5 ** 2 - 2.5 ** 2)) / md) < 0.003
      and abs(hi1[c1, c1 + 25] - (3 + math.sqrt(3.5 ** 2 - 2.5 ** 2)) / md) < 0.003)
check("allowance widens the neck by its radius",
      hi1[c1, c1 + 20] >= NECK and hi1[c1, c1 + 21] < NECK)


# --------------------------------------------------------------------------
# Floor / ceiling selection
# --------------------------------------------------------------------------
print("floor/ceiling selection")
g = Gaps.from_lists((1, 3), [1, 1, 2], [0.2, 0.6, 0.3], [0.4, 0.8, 1.0])
top = np.array([[0.0, 0.1, 0.1]])
F, C, act = _floor_ceil_at(g, g.pixel_index(), top, 0.5)
check("no gap: top surface floor, open sky", F[0, 0] == 0.0 and C[0, 0] < -1e5 and not act[0, 0])
check("floor and ceiling are float32", F.dtype == C.dtype == np.float32)
f32 = np.float32
check("depth in solid below gap 0 uses gap 0", F[0, 1] == f32(0.4) and C[0, 1] == f32(0.2))
F, C, act = _floor_ceil_at(g, g.pixel_index(), top, 0.7)
check("depth inside gap 1 uses gap 1", F[0, 1] == f32(0.8) and C[0, 1] == f32(0.6))
F, C, act = _floor_ceil_at(g, g.pixel_index(), top, 0.25)
check("depth above every gap ceiling: no gap", F[0, 2] == f32(0.1) and not act[0, 2])


def floor_ceil_reference(gaps, top, d):
    """Every column's deepest gap with ceil < d, picked from scratch, in
    the picker's float32."""
    F = top.astype(np.float32)
    C = np.full(top.shape, -2.0e6, np.float32)
    act = np.zeros(top.shape, bool)
    off = gaps.offsets
    for p in range(top.size):
        for k in range(off[p], off[p + 1]):
            if gaps.ceil[k] < d:
                F.flat[p], C.flat[p], act.flat[p] = gaps.floor[k], gaps.ceil[k], True
    return F, C, act


# Random stacks of up to 4 gaps per column, with ceilings on a coarse grid so
# that equal ceilings occur within and across columns; depths rising (the
# picker's own case), repeated, and falling back (it starts over).
rng_p = np.random.default_rng(7)
pix_p, ceil_p, floor_p = [], [], []
for p in range(300):
    edges = np.sort(rng_p.integers(0, 20, 2 * rng_p.integers(0, 5)) / 20.0)
    for c_, f_ in zip(edges[0::2], edges[1::2]):
        pix_p.append(p); ceil_p.append(c_); floor_p.append(f_)
gp = Gaps.from_lists((15, 20), pix_p, ceil_p, floor_p)
top_p = rng_p.random((15, 20)) * 0.05
picker = _GapPicker(gp, gp.pixel_index(), top_p)
ok = True
for d in [0.0, 0.05, 0.05, 0.1, 0.3, 0.30001, 0.55, 0.2, 0.6, 0.95, 1.0, 2.0]:
    got = picker.advance(d)
    ref = floor_ceil_reference(gp, top_p, d)
    ok &= all(np.array_equal(a, b) for a, b in zip(got, ref))
check("incremental picks equal from-scratch picks at every depth", ok)

# Column 0: a gap at the top, then one starting at that gap's floor; column
# 1: a gap starting above its top (not merged); column 2: a gap at the top,
# then solid, then another gap.
g_top = Gaps.from_lists((1, 3), [0, 0, 1, 2, 2], [0.3, 0.5, 0.2, 0.4, 0.8],
                        [0.5, 0.9, 0.9, 0.6, 1.0])
d_top, g_open = _open_to_sky(np.array([[0.3, 0.3, 0.4]], np.float32), g_top)
check("gaps starting at the top surface merge into the sky, down the column",
      np.allclose(d_top, [[0.9, 0.3, 0.6]]) and list(g_open.counts[0]) == [0, 1, 1])
check("a gap below solid keeps its ceiling and floor",
      np.allclose(g_open.ceil, [0.2, 0.8]) and np.allclose(g_open.floor, [0.9, 1.0]))

rg = _resample_gaps(g, (1, 5))
check("nearest resample keeps each column's gaps",
      list(rg.counts[0]) == [0, 0, 2, 1, 1]
      and np.allclose(rg.ceil[rg.offsets[2]:rg.offsets[3]], [0.2, 0.6]))
pg = pad_gaps(g, 1, 2)
check("pad_gaps shifts gaps by the margin", pg.shape == (3, 7)
      and list(pg.counts[1]) == [0, 0, 0, 2, 1, 0, 0])


# --------------------------------------------------------------------------
# Escape routes: free space with sky on the left, a solid ring enclosing a
# free pocket, and a solid wall the route must go around
# --------------------------------------------------------------------------
print("escape routes")
from scipy.ndimage import binary_erosion, minimum_filter
from skimage.graph import MCP_Geometric
yy, xx = np.mgrid[:60, :60]
g_e = np.ones((60, 60))
g_e[(np.hypot(yy - 30, xx - 40) >= 8) & (np.hypot(yy - 30, xx - 40) <= 10)] = -1.0
g_e[5:40, 20:23] = -1.0
g_sky_e = np.where(xx < 12, 1.0, -1.0)
lev = _Level(0.5, 0, 0, g_e, g_sky_e, 1e-6)
# The full search through all free space, seeded at the whole sky frontier.
sq = np.ones((3, 3), bool)
dom = binary_erosion(g_e >= -1e-6, structure=sq)
st = binary_erosion(g_sky_e >= -1e-6, structure=sq) & dom
fr = st & ~binary_erosion(st, structure=sq)
cum_full, _ = MCP_Geometric(np.where(dom, 1.0, np.inf), fully_connected=True).find_costs(
    list(zip(*np.nonzero(fr))))
check("escape costs equal the search through all free space",
      np.array_equal(lev.cum, np.where(st, 0.0, cum_full)))
check("a pocket enclosed by solid has no escape", np.isinf(lev.cum[30, 40])
      and lev.connect((30.0, 40.0)) is None)
route = lev.connect((20.0, 30.0))
path = None if route is None else route[1].astype(int)
check("a route around the wall starts in the sky and ends at the point",
      path is not None and st[tuple(path[0])] and np.hypot(*(path[-1] - (20, 30))) <= 2.9
      and all(g_e[r, c] >= 0 for r, c in path)
      and (path[:, 0].min() < 5 or path[:, 0].max() >= 40))
# The ring alone in open sky: the pocket is a search window of its own,
# with no sky next to it.
g_r = np.where((np.hypot(yy - 30, xx - 30) >= 8) & (np.hypot(yy - 30, xx - 30) <= 10), -1.0, 1.0)
lev_r = _Level(0.5, 0, 0, g_r, np.where(np.hypot(yy - 30, xx - 30) <= 10, -1.0, 1.0), 1e-6)
check("a pocket alone in its own window has no escape",
      lev_r.reachable and np.isinf(lev_r.cum[30, 30]) and lev_r.connect((30.0, 30.0)) is None)


# --------------------------------------------------------------------------
# Reached-overhang dilation: the same as a binary dilation by the disk
# --------------------------------------------------------------------------
print("disk dilation")
from scipy.ndimage import binary_dilation
_rng = np.random.default_rng(3)
for _name, _mask in [("sparse points", _rng.random((90, 70)) < 0.01),
                     ("dense blobs", _rng.random((90, 70)) < 0.4),
                     ("single pixel at the border", np.pad(np.ones((1, 1), bool), ((0, 89), (69, 0))))]:
    for _r in (1.0, 2.5, 5.0, 7.3, 12.0, 30.0):
        _n = int(_r)
        _yy, _xx = np.mgrid[-_n:_n + 1, -_n:_n + 1]
        check(f"{_name}, radius {_r} px",
              np.array_equal(_disk_dilation(_mask, _r),
                             binary_dilation(_mask, structure=_yy ** 2 + _xx ** 2 <= _r ** 2)))

# --------------------------------------------------------------------------
# Dexels from a mesh: the inverted cone on a plate, as an ASCII STL
# --------------------------------------------------------------------------
print("dexels")


def _frustum_and_plate(n=96, plate=20.0, hp=2.0):
    """Closed triangles (outward winding) for the cone on a plate, in mm,
    plate top at z = hp: two closed shells touching at the cone's base."""

    def orient(tris, centre):
        tris = np.array(tris, np.float64)
        for k, t in enumerate(tris):
            nrm = np.cross(t[1] - t[0], t[2] - t[0])
            if np.dot(nrm, t.mean(axis=0) - centre) < 0:
                tris[k] = t[[0, 2, 1]]
        return tris

    def quads(*qs):
        out = []
        for a, b, c_, d_ in qs:
            out.extend([(a, b, c_), (a, c_, d_)])
        return out

    P = plate
    v = [(-P, -P, 0), (P, -P, 0), (P, P, 0), (-P, P, 0),
         (-P, -P, hp), (P, -P, hp), (P, P, hp), (-P, P, hp)]
    box = quads((v[0], v[3], v[2], v[1]), (v[4], v[5], v[6], v[7]),
                (v[0], v[1], v[5], v[4]), (v[1], v[2], v[6], v[5]),
                (v[2], v[3], v[7], v[6]), (v[3], v[0], v[4], v[7]))
    cone = []
    ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
    for i in range(n):
        a0, a1 = ang[i], ang[(i + 1) % n]
        b0 = (RB * math.cos(a0), RB * math.sin(a0), hp)
        b1 = (RB * math.cos(a1), RB * math.sin(a1), hp)
        t0 = (RT * math.cos(a0), RT * math.sin(a0), hp + HC)
        t1 = (RT * math.cos(a1), RT * math.sin(a1), hp + HC)
        cone += quads((b0, b1, t1, t0))
        cone.append(((0, 0, hp + HC), t0, t1))
        cone.append(((0, 0, hp), b1, b0))
    return np.concatenate([orient(box, np.array([0, 0, hp / 2])),
                           orient(cone, np.array([0, 0, hp + HC / 2]))])


def _box(x0, x1, y0, y1, z0, z1):
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    out = []
    for a, b, c_, d_ in [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                         (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]:
        out += [(v[a], v[b], v[c_]), (v[a], v[c_], v[d_])]
    return np.array(out, np.float64)


def _write_ascii_stl(path, tris):
    with open(path, 'w') as f:
        f.write("solid t\n")
        for t in tris:
            f.write(" facet normal 0 0 0\n  outer loop\n")
            for v in t:
                f.write(f"   vertex {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}\n")
            f.write("  endloop\n endfacet\n")
        f.write("endsolid t\n")


with tempfile.TemporaryDirectory() as tmp:
    stl_path = os.path.join(tmp, "cone.stl")
    _write_ascii_stl(stl_path, _frustum_and_plate())
    tris = load_stl(stl_path)
n_mesh = 160                                   # 40 mm in 0.25 mm cells
dex = generate_dexels(tris, n_mesh, n_mesh)
hm = generate_heightmap(tris, n_mesh, n_mesh)
counts = np.diff(dex.offsets).reshape(dex.shape)
check("Dexels.top is exactly the heightmap",
      np.array_equal(np.isnan(dex.top), np.isnan(np.flipud(hm)))
      and np.array_equal(dex.top[~np.isnan(dex.top)], np.flipud(hm)[~np.isnan(dex.top)]))
mm = -20.0 + (np.arange(n_mesh) + 0.5) * 40.0 / n_mesh   # cell centres
rows, cols = np.mgrid[0:n_mesh, 0:n_mesh]
xx, yy = mm[cols], mm[::-1][rows]
rr = np.hypot(xx, yy)
# Columns reduced to their top hit: a ray through the mesh's outline, where
# float rounding can drop one of two coincident crossings.
cnt_now = np.diff(dex.offsets).reshape(dex.shape)
on_silhouette = (np.abs(rr - RT) < 0.2) | (np.abs(xx) > 19.9) | (np.abs(yy) > 19.9)
check("inconsistent columns only where a ray grazes the outline",
      not np.any((cnt_now == 1) & ~on_silhouette))
under = (rr > RB + 0.3) & (rr < RT - 0.3)
check("columns under the overhang have 4 hits (top, flank, plate top, plate bottom)",
      np.all(counts[under] == 4))
check("columns through the cone core have 2 hits (cap/plate seam cancels)",
      np.all(counts[rr < RB - 0.3] == 2))
check("plate-only columns have 2 hits", np.all(counts[(rr > RT + 0.3) & (np.abs(xx) < 19.5)
                                                        & (np.abs(yy) < 19.5)] == 2))
i = int(np.flatnonzero((under & (np.abs(rr - 11.0) < 0.2)).ravel())[0])
zc = dex.z[dex.offsets[i]:dex.offsets[i + 1]]
flank = 2.0 + HC * (rr.ravel()[i] - RB) / (RT - RB)
check("flank hit at the analytic height", abs(zc[1] - flank) < 0.05 and abs(zc[2] - 2.0) < 1e-6)

open_tris = _frustum_and_plate()[2:]          # drop the plate bottom
dex_open = generate_dexels(open_tris, n_mesh, n_mesh)
cnt_open = np.diff(dex_open.offsets).reshape(dex_open.shape)
check("open-bottom columns end in a bottomless solid (odd count)",
      np.all(cnt_open[(rr > RT + 0.3) & (np.abs(xx) < 19.5) & (np.abs(yy) < 19.5)] % 2 == 1))
flipped = generate_dexels(_frustum_and_plate()[:, [0, 2, 1]], n_mesh, n_mesh)
check("an inside-out mesh gives the same dexels",
      np.array_equal(flipped.offsets, dex.offsets) and np.allclose(flipped.z, dex.z))


def _bicone(n=64, r=10.0, h=5.0):
    """Closed triangles (outward winding) of two cones base to base: a rim
    of radius r at z = 0, apexes at z = +-h. Rim vertices at 0, 90, 180 and
    270 degrees lie on the mesh's XY bounds."""
    a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    rim = np.stack([r * np.cos(a), r * np.sin(a), np.zeros(n)], axis=1)
    rim[np.abs(rim) < 1e-12] = 0.0
    up, dn = np.array([0.0, 0.0, h]), np.array([0.0, 0.0, -h])
    tris = []
    for i in range(n):
        p, q = rim[i], rim[(i + 1) % n]
        tris.append([p, q, up])
        tris.append([q, p, dn])
    return np.array(tris)


# A ray through a rim vertex grazes it: the upper and lower cone's hits
# cancel, yet the heightmap has a top there. A small cube beside the bicone
# widens the x bounds to -10..14, so with 81 cells across them the rim
# vertex at (10, 0) is cell 67's centre (-10 + 67.5 * 24 / 81), on row 40.
bic = _bicone()
bic_g = np.concatenate([bic, _box(13.5, 14.0, -1.0, 1.0, -1.0, 1.0)])
dex_b = generate_dexels(bic_g, 81, 81)
nb = np.diff(dex_b.offsets)
first_b = np.full(nb.size, np.nan)
first_b[nb > 0] = dex_b.z[dex_b.offsets[:-1][nb > 0]]
cov_b = ~np.isnan(dex_b.top.ravel())
check("a grazed rim keeps the heightmap's top as the first crossing",
      np.array_equal(first_b[cov_b], dex_b.top.ravel()[cov_b]) and not np.any(nb[~cov_b]))
i_b = 40 * 81 + 67                                # (x, y) = (10, 0), the rim's tip
check("a grazed rim is a zero-thickness solid with air below",
      list(dex_b.z[dex_b.offsets[i_b]:dex_b.offsets[i_b + 1]]) == [0.0, 0.0]
      and dex_b.n_invalid == 0)

# Each closed shell faces out of the solid on its own: a body wound
# inside-out beside a larger, correctly wound one, and a cavity whatever
# its own winding.
plate = _box(0.0, 20.0, 0.0, 20.0, 0.0, 1.0)
block = _box(5.0, 15.0, 5.0, 15.0, 3.0, 5.0)
cavity = _box(5.0, 15.0, 5.0, 15.0, 2.0, 6.0)[:, [0, 2, 1]]   # faces into the cavity
outer = _box(0.0, 20.0, 0.0, 20.0, 0.0, 8.0)
mid = 20 * 41 + 20                                             # (x, y) = (10, 10)


def _column(d, i):
    return list(d.z[d.offsets[i]:d.offsets[i + 1]])


dex_f = generate_dexels(np.concatenate([plate, block[:, [0, 2, 1]]]), 41, 41)
check("an inside-out body beside a larger shell floats above it",
      dex_f.n_invalid == 0 and _column(dex_f, mid) == [5.0, 3.0, 1.0, 0.0])
dex_h = generate_dexels(np.concatenate([outer, cavity]), 41, 41)
dex_h2 = generate_dexels(np.concatenate([outer, cavity[:, [0, 2, 1]]]), 41, 41)
check("a cavity is air inside the solid, whichever way its shell is wound",
      dex_h.n_invalid == 0 and _column(dex_h, mid) == [8.0, 6.0, 2.0, 0.0]
      and np.array_equal(dex_h2.offsets, dex_h.offsets) and np.allclose(dex_h2.z, dex_h.z))


# --------------------------------------------------------------------------
# composite_gaps: the STL layer's gaps land where the composite top is its own
# --------------------------------------------------------------------------
print("composite_gaps")
raw, alpha = normalize_and_orient(hm, mesh_z_bounds(tris))
layer = Layer(name="cone", raw=raw, source_kind="stl", alpha=alpha)
layer.dexels = dex
shape = (n_mesh, n_mesh)
ppm = n_mesh / 40.0
comp = to_depth(composite([layer], shape, ppm, ppm, "white"), "white", False)
gp, warns = composite_gaps([layer], shape, ppm, ppm, "white", comp)
gc = gp.counts
check("one gap per column under the overhang", np.all(gc[under] == 1) and not warns)
check("no gaps outside the overhang", gc[~((rr > RB - 0.3) & (rr < RT + 0.3))].sum() == 0)
j = int(np.flatnonzero((under & (np.abs(rr - 11.0) < 0.2)).ravel())[0])
k = gp.offsets[j]
# depth = 1 - z / 8 over the mesh's z bounds: the plate bottom (z = 0) at
# full depth, the plate top (z = 2) at 0.75
from layers import _layer_depth_affine
a_, b_ = _layer_depth_affine(layer, "white")
flank_z = 2.0 + HC * (rr.ravel()[j] - RB) / (RT - RB)
check("gap ceiling = flank depth, floor = plate top, as the layer maps depth",
      abs(gp.ceil[k] - (a_ * flank_z + b_)) < 0.01
      and abs(gp.floor[k] - min(a_ * 2.0 + b_, 1.0)) < 1e-6)
check("top-surface depth of the gap columns matches the composite",
      np.all(np.abs(comp[under] - (a_ * 8.0 + b_)) < 1e-4))

shifted = Layer(name="cone", raw=raw, source_kind="stl", alpha=alpha,
                offset_x_mm=4.0, mirror="Vertical axis")
shifted.dexels = dex
comp_s = to_depth(composite([shifted], shape, ppm, ppm, "white"), "white", False)
gs, _ = composite_gaps([shifted], shape, ppm, ppm, "white", comp_s)
rr_s = np.hypot(xx + 4.0, yy)                   # offset +4 then mirrored to -4
under_s = (rr_s > RB + 0.4) & (rr_s < RT - 0.4)
check("placement and Mirror move the gaps with the layer",
      np.all(gs.counts[under_s] == 1)
      and gs.counts[~((rr_s > RB - 0.4) & (rr_s < RT + 0.4))].sum() == 0)

cover = Layer(name="block", raw=np.full(shape, 0.5, np.float32), source_kind="image",
              scale_pct=50.0)
comp_c = to_depth(composite([layer, cover], shape, ppm, ppm, "white"), "white", False)
gcv, _ = composite_gaps([layer, cover], shape, ppm, ppm, "white", comp_c)
covered = (np.abs(xx) < 9.5) & (np.abs(yy) < 9.5)
check("a layer covering the STL hides its gaps", gcv.counts[covered].sum() == 0
      and gcv.counts[under & ~((np.abs(xx) < 10.5) & (np.abs(yy) < 10.5))].min() == 1)

inv = Layer(name="cone", raw=raw, source_kind="stl", alpha=alpha,
            min_depth_pct=100.0, max_depth_pct=0.0)
inv.dexels = dex
comp_i = to_depth(composite([inv], shape, ppm, ppm, "white"), "white", False)
gi, warns_i = composite_gaps([inv], shape, ppm, ppm, "white", comp_i)
check("inverted polarity is ignored with a warning",
      gi.counts.sum() == 0 and len(warns_i) == 1)

# The plate top lies above full depth (the plate bottom, the mesh's lowest
# point, is at full depth), so the air under the flank is enclosed.
closed, open_bottom = overhang_masks(gp)
check("overhang over the plate is closed",
      np.all(closed[under]) and not open_bottom.any()
      and not closed[~((rr > RB - 0.3) & (rr < RT + 0.3))].any())
# With the layer's Max depth at 80 % the whole mesh floats above full depth:
# air from its bottom face down to the stock's bottom face is open-bottom.
shallow = Layer(name="cone", raw=raw, source_kind="stl", alpha=alpha, max_depth_pct=80.0)
shallow.dexels = dex
comp_sh = to_depth(composite([shallow], shape, ppm, ppm, "white"), "white", False)
gsh, _ = composite_gaps([shallow], shape, ppm, ppm, "white", comp_sh)
closed_sh, open_sh = overhang_masks(gsh)
plate_only = (rr > RT + 0.3) & (np.abs(xx) < 19.5) & (np.abs(yy) < 19.5)
check("a floating mesh: open-bottom under its bottom face, closed under the flank",
      np.all(open_sh[plate_only]) and np.all(closed_sh[under])
      and not (open_sh & closed_sh).any())


# Partial coverage: the bicone (a floating lens: its lower half overhangs
# open air) shifted by a fraction of a pixel, so its outline pixels are
# partly covered and blend with what lies beneath.
raw_b, alpha_b = normalize_and_orient(generate_heightmap(bic, 80, 80), mesh_z_bounds(bic))
lens = Layer(name="lens", raw=raw_b, source_kind="stl", alpha=alpha_b, offset_x_mm=0.1)
lens.dexels = generate_dexels(bic, 80, 80)
ppm_b = 80 / 20.0
_, cov_l = __import__("layers").resample_layer(lens, (80, 80), ppm_b, ppm_b)
edge_l = (cov_l > 1e-3) & (cov_l < 0.999)
for bg in (1.0, 0.0):
    comp_l = to_depth(composite([lens], (80, 80), ppm_b, ppm_b, "white", background_depth=bg),
                      "white", False)
    gl, _ = composite_gaps([lens], (80, 80), ppm_b, ppm_b, "white", comp_l,
                           background_depth=bg)
    pix_l = gl.pixel_index()
    on_edge = edge_l.ravel()[pix_l]
    if bg == 1.0:
        open_to_bed = np.zeros(80 * 80, bool)
        open_to_bed[pix_l[gl.floor >= 1.0]] = True
        check("partly covered outline over a full-depth background: air down to it",
              edge_l.sum() > 20 and np.all(open_to_bed.reshape(80, 80)[edge_l]))
        check("partly covered outline: gaps start at or below the composite top",
              np.all(gl.ceil[on_edge] >= comp_l.ravel()[pix_l[on_edge]] - 1e-9))
    else:
        check("partly covered outline over uncut stock: no air below its top",
              not on_edge.any() and gl.counts[~edge_l & (cov_l >= 0.999)].sum() > 0)


# Every cell centre, the outermost ones included, lies on the top face.
for n in (41, 57):
    box = _box(0, 10, 0, 10, 1.234, 9.876)
    hm_b = generate_heightmap(box, n, n)
    dex_b = generate_dexels(box, n, n)
    check(f"cube {n}x{n}: every pixel's height is the top face, edges included",
          np.allclose(hm_b, 9.876, rtol=0, atol=1e-9)
          and np.allclose(dex_b.top, 9.876, rtol=0, atol=1e-9))
    raw_b, _ = normalize_and_orient(hm_b, mesh_z_bounds(box))
    check(f"cube {n}x{n}: a flat top normalises to the top of the mesh's z bounds",
          np.all(raw_b == 1.0) and dex_b.z_bounds == (1.234, 9.876))

# A cube's bottom face maps to full depth only up to rounding (z 3..13 gives
# 1 - 2e-16): it rests on the stock's bottom face and leaves no gap there.
for z0, z1 in [(3.0, 13.0), (-12.7, 3.3), (1.234, 9.876), (-3.3, -0.7)]:
    box = _box(0, 10, 0, 10, z0, z1)
    raw_b, alpha_b = normalize_and_orient(generate_heightmap(box, 41, 41), mesh_z_bounds(box))
    for pct, floating in ((100.0, False), (80.0, True)):
        lb = Layer(name="cube", raw=raw_b, source_kind="stl", alpha=alpha_b,
                   max_depth_pct=pct)
        lb.dexels = generate_dexels(box, 41, 41)
        comp_b = to_depth(composite([lb], (41, 41), 4.1, 4.1, "white"), "white", False)
        gb, _ = composite_gaps([lb], (41, 41), 4.1, 4.1, "white", comp_b)
        closed_b, open_b = overhang_masks(gb)
        if floating:
            check(f"cube z {z0}..{z1} at 80 % Max depth floats (open-bottom)",
                  open_b.all() and not closed_b.any())
        else:
            check(f"cube z {z0}..{z1} on full depth has no gaps", gb.counts.sum() == 0)


# --------------------------------------------------------------------------
# Undercut toolpath on the analytic cone with a Lollipop
# --------------------------------------------------------------------------
print("undercut toolpath: inverted cone, Lollipop")
depth, gaps = cone_fixture()
tool = lollipop()                                 # R = 3, neck r = 1.5 -> reach 1.5
prev = depth.copy()                               # 2.5D roughing done
tp = compute_undercut_toolpath(depth, gaps, tool, 0.5, 30.0, HC,
                               SIZE_MM, SIZE_MM, previous_result=prev)
pts = np.array([p for s in tp.segments for p in s])
rho = np.hypot(pts[:, 0] - AXIS[0], pts[:, 1] - AXIS[1])
check("produces chains", len(tp.segments) > 0)
check("the head reaches under the lip (>= 1 mm)", rho.min() - 3.0 < RT - 1.0)
check("the neck axis stays outside the lip by the neck radius",
      rho.min() >= RT + 1.5 - 0.01)
check("no tool/part collision (sampled tool shrunk by 0.15 mm)",
      collisions(tp, tool, 0.15) == 0)
check("every chain starts and ends where a vertical plunge is clear",
      all(plunge_ok(*s[0], tool, 0.15) and plunge_ok(*s[-1], tool, 0.15)
          for s in tp.segments))
check("every chain stays at one depth", all(len({round(p[2], 9) for p in s}) == 1
                                            for s in tp.segments))
zs = [s[0][2] for s in tp.segments]
check("levels are cut top-down", all(a >= b - 1e-9 for a, b in zip(zs, zs[1:])))
check("the previous result is passed through unchanged", np.array_equal(tp.result, prev))
check("no warnings on a reachable undercut", tp.metadata['warnings'] == [])
_r_px = np.hypot(np.mgrid[0:N_PX, 0:N_PX][1] / PX - AXIS[0],
                 (N_PX - 1 - np.mgrid[0:N_PX, 0:N_PX][0]) / PX - AXIS[1])
reach = tp.undercut_reach
check("undercut_reach is on the depth map's grid",
      reach is not None and reach.shape == depth.shape and reach.dtype == bool)
check("undercut_reach covers the lip's outer band",
      np.all(reach[(_r_px > RT - 0.75) & (_r_px < RT - 0.25)]))
check("undercut_reach stays near the lip",
      not reach[_r_px < RB].any() and not reach[_r_px > RT + 6.5].any())

# Rings within a level: cut from open sky toward the wall (small step-over).
tp_r = compute_undercut_toolpath(depth, gaps, tool, 0.5, 8.0, HC,
                                 SIZE_MM, SIZE_MM, previous_result=prev)
check("small step-over: no tool/part collision", collisions(tp_r, tool, 0.15) == 0)
lvl = {}
for s in tp_r.segments:
    lvl.setdefault(round(s[0][2], 6), []).append(np.array(s))
ordered_ok, n_multi = True, 0
for z, segs in lvl.items():
    allp = np.vstack(segs)
    r_all = np.hypot(allp[:, 0] - AXIS[0], allp[:, 1] - AXIS[1])
    under_pts = r_all < 14.99                    # not reachable by a plunge
    if under_pts.sum() < 20:
        continue
    r_u = r_all[under_pts]
    half = len(r_u) // 2
    if np.ptp(r_u) > 0.8:
        n_multi += 1
        ordered_ok &= r_u[:half].mean() > r_u[half:].mean()
check("some level has more than one ring", n_multi > 0)
check("rings run from open sky inward, waterline last", ordered_ok)
# One undercut region: its chains run top-down from the very first one,
# although some chains' lead paths and edge points lie outside the region.
zs_r = [s[0][2] for s in tp_r.segments]
check("one region: chains top-down from the first", zs_r == sorted(zs_r, reverse=True))

# Climb: uncut material (the cone axis side) on the right of travel.
seg = max(tp.segments, key=len)
a = np.array(seg)
mid = len(a) // 2
tang = a[mid + 1, :2] - a[mid - 1, :2]
to_axis = np.array(AXIS) - a[mid, :2]
check("Climb keeps the material on the right", cross2(tang, to_axis) < 0)

tp_conv = compute_undercut_toolpath(depth, gaps, tool, 0.5, 30.0, HC, SIZE_MM, SIZE_MM,
                                    previous_result=prev, cut_direction="Conventional")
a = np.array(max(tp_conv.segments, key=len))
mid = len(a) // 2
tang = a[mid + 1, :2] - a[mid - 1, :2]
check("Conventional keeps the material on the left",
      cross2(tang, np.array(AXIS) - a[mid, :2]) > 0)


print("undercut toolpath: links between levels")
# Consecutive chains a level apart: where the straight move from one's end
# to the next one's start stays in clear sky, the chain runs on to above
# that start and G-code generation descends there without a retract.
_pairs = list(zip(tp.segments, tp.segments[1:]))
_linked = [(a, b) for a, b in _pairs
           if abs(a[-1][0] - b[0][0]) < 1e-4 and abs(a[-1][1] - b[0][1]) < 1e-4]
check("level changes are linked where the move stays in clear sky",
      len(_linked) >= 3 and all(b[0][2] < a[-1][2] for a, b in _linked))
check("a linked level change is no retract",
      sum(1 for k, _ in tp.iter_moves(z_safe=5.0) if k == 'rapid_retract')
      == len(_pairs) - len(_linked) + 1)


def _move_clear(p, q, step=0.1):
    p, q = np.asarray(p, float), np.asarray(q, float)
    n = max(2, int(np.ceil(np.hypot(*(q[:2] - p[:2])) / step)) + 1)
    return all(plunge_ok(*(p + (q - p) * t), tool, 0.15) for t in np.linspace(0, 1, n))


check("a link's move and descent stay in clear sky",
      all(_move_clear(a[-2], a[-1]) and plunge_ok(*b[0], tool, 0.15) for a, b in _linked))


print("undercut toolpath: T-Slot and Dovetail")
for t_tool in (Tool("T-Slot", 6.0, neck_diameter_mm=3.0, head_height_mm=1.5),
               Tool("Dovetail", 7.0, neck_diameter_mm=3.0, head_height_mm=2.0,
                    dovetail_angle_deg=60.0)):
    tp_t = compute_undercut_toolpath(depth, gaps, t_tool, 0.5, 30.0, HC,
                                     SIZE_MM, SIZE_MM, previous_result=prev)
    p_t = np.array([p for s_ in tp_t.segments for p in s_])
    check(f"{t_tool.profile}: reaches under the lip",
          len(tp_t.segments) > 0
          and np.hypot(p_t[:, 0] - AXIS[0], p_t[:, 1] - AXIS[1]).min()
          - t_tool.diameter_mm / 2 < RT - 0.5)
    check(f"{t_tool.profile}: no tool/part collision", collisions(tp_t, t_tool, 0.15) == 0)
    check(f"{t_tool.profile}: chains start and end plunge-clear",
          all(plunge_ok(*s_[0], t_tool, 0.15) and plunge_ok(*s_[-1], t_tool, 0.15)
              for s_ in tp_t.segments))


print("undercut toolpath: overhang on one side only")
# Right half overhangs as before; the left half is a plain vertical wall at
# RB, whose waterline clear sky forms by itself.
_rows, _cols = np.mgrid[0:N_PX, 0:N_PX]
_x, _y = _cols / PX, (N_PX - 1 - _rows) / PX
_r = np.hypot(_x - AXIS[0], _y - AXIS[1])
_right = _x > AXIS[0]
depth_h = np.where((_r < RB) | ((_r < RT) & _right), 0.0, 1.0).astype(np.float32)
_pix = np.flatnonzero(((_r > RB) & (_r < RT) & _right).ravel())
gaps_h = Gaps.from_lists((N_PX, N_PX), _pix, 1.0 - (_r.ravel()[_pix] - RB) / (RT - RB),
                         np.ones(_pix.size))


def half_cone_solid(xs, ys, zs):
    """The cone on its right half, a cylinder of radius RB on its left; the
    face between them half a pixel right of the axis, where the pixel grid
    puts it."""
    zr = zs + HC
    in_cyl = (zr >= 0) & (zs <= 0) & (np.hypot(xs - AXIS[0], ys - AXIS[1]) <= RB)
    return np.where(xs > AXIS[0] + 0.5 / PX, cone_solid(xs, ys, zs), (zr < 0) | in_cyl)


tp_h = compute_undercut_toolpath(depth_h, gaps_h, tool, 0.5, 30.0, HC, SIZE_MM, SIZE_MM,
                                 previous_result=depth_h.copy())
lens_h = [np.hypot(*np.diff(np.array(s)[:, :2], axis=0).T).sum() for s in tp_h.segments]
check("one chain per level, not fragments along the plain wall",
      len(tp_h.segments) == len({s[0][2] for s in tp_h.segments}) and min(lens_h) > 20.0)
# The overhang side is the cone test's; check the plain-wall side here.
tp_h_left = SimpleNamespace(segments=[[p for p in s if p[0] < AXIS[0]] for s in tp_h.segments])
check("one-sided overhang: no tool/part collision along the plain wall",
      collisions(tp_h_left, tool, 0.15, solid=half_cone_solid) == 0)


print("undercut toolpath: two stacked grooves")
# A pulley of radius 15 mm, 16 mm tall, with two semicircular grooves of
# radius 3.5 mm about the rim at depths 4 and 12: a 1 mm middle flange at
# depth 7.5-8.5 between them. Cutting the upper groove's lower arm puts the
# Lollipop's tip below the middle flange, while its head stays in the upper
# groove.
RP, RG, HP = 15.0, 3.5, 16.0
depth_p = np.where(_r < RP, 0.0, 1.0).astype(np.float32)
_pix = np.flatnonzero(((_r > RP - RG) & (_r < RP)).ravel())
_h = np.sqrt(RG * RG - (RP - _r.ravel()[_pix]) ** 2)
gaps_p = Gaps.from_lists((N_PX, N_PX), np.r_[_pix, _pix],
                         np.r_[4.0 - _h, 12.0 - _h] / HP, np.r_[4.0 + _h, 12.0 + _h] / HP)


def pulley_solid(xs, ys, zs):
    rr_ = np.hypot(xs - AXIS[0], ys - AXIS[1])
    d_ = -zs
    return (((rr_ <= RP) & (d_ >= 0) & (np.hypot(RP - rr_, d_ - 4.0) >= RG)
             & (np.hypot(RP - rr_, d_ - 12.0) >= RG)) | (d_ > HP))


tool_p = Tool("Lollipop", 5.0, neck_diameter_mm=2.0)
tp_p = compute_undercut_toolpath(depth_p, gaps_p, tool_p, 0.5, 40.0, HP, SIZE_MM, SIZE_MM,
                                 previous_result=depth_p.copy())
levels_p = {round(-s[0][2], 6) for s in tp_p.segments}
check("the upper groove's lower arm is cut with the tip below the middle flange",
      {9.0, 9.5, 10.0} <= levels_p)
# 0.3 mm: the rim's vertical face falls between pixel centres.
check("stacked grooves: no tool/part collision",
      collisions(tp_p, tool_p, 0.3, solid=pulley_solid) == 0)


def zigzags_per_mm(seg):
    """How often a path's turning direction flips, per mm: a contour along
    a wall keeps the pixel grid's stair-steps unless simplified away."""
    a = np.array(seg)[:, :2]
    v = np.diff(a, axis=0)
    turn = np.sign(v[:-1, 0] * v[1:, 1] - v[:-1, 1] * v[1:, 0])
    return np.count_nonzero(turn[1:] * turn[:-1] < 0) / np.hypot(*v.T).sum()


check("rings along a vertical rim are simplified smooth, like Contour's",
      max(zigzags_per_mm(s) for s in tp_p.segments if len(s) > 20) < 0.3)


print("undercut toolpath: scaled STL layer")
# The bicone lens scaled to 99 %: its outline pixels are partly covered, and
# their gaps start at the blended top. Merged into the sky, the plunge test
# agrees with them, and no false undercut zone rings the outline.
raw_s, alpha_s = normalize_and_orient(generate_heightmap(bic, 80, 80), mesh_z_bounds(bic))
lens_s = Layer(name="lens", raw=raw_s, source_kind="stl", alpha=alpha_s, scale_pct=99.0)
lens_s.dexels = generate_dexels(bic, 80, 80)
comp_s = to_depth(composite([lens_s], (80, 80), 4.0, 4.0, "white", background_depth=1.0),
                  "white", False)
g_s, _ = composite_gaps([lens_s], (80, 80), 4.0, 4.0, "white", comp_s, background_depth=1.0)
comp_sp = np.pad(comp_s, 40, constant_values=1.0).astype(np.float32)
tool_s = Tool("Lollipop", 4.0, neck_diameter_mm=1.5)
tp_sc = compute_undercut_toolpath(comp_sp, pad_gaps(g_s, 40, 40), tool_s, 0.5, 30.0, 10.0,
                                  40.0, 40.0, previous_result=comp_sp.copy(), origin="Center")
per_level = {}
for s in tp_sc.segments:
    per_level[s[0][2]] = per_level.get(s[0][2], 0) + 1
check("scaled layer: one chain per level", len(per_level) >= 4
      and set(per_level.values()) == {1} and tp_sc.metadata['warnings'] == [])


def lens_solid(xs, ys, zs):
    """The bicone at 99 %, its rim 5 mm down (max depth 10 mm)."""
    return np.abs(zs + 5.0) <= 5.0 * (1.0 - np.hypot(xs, ys) / 9.9)


# 0.35 mm: the outline pixels' blended top leaves the outermost fraction of
# a pixel of the knife-edge rim unseen, as it does for every planner.
check("scaled layer: no tool/part collision",
      collisions(tp_sc, tool_s, 0.35, solid=lens_solid) == 0)


print("placed STL rasters")
from layers import place_stl_layer, placed_raster, resample_layer
# 1:1: placed on the canvas grid, the cone is its own raster, bit for bit.
raw_c, alpha_c = normalize_and_orient(generate_heightmap(tris, n_mesh, n_mesh),
                                      mesh_z_bounds(tris))
cone_l = Layer(name="cone", raw=raw_c, source_kind="stl", alpha=alpha_c, path="cone.stl")
pr_c = place_stl_layer(cone_l, tris, (n_mesh, n_mesh), 4.0, 4.0, with_dexels=True)
dex_c = generate_dexels(tris, n_mesh, n_mesh)
check("1:1 placement: the placed raster is the raster itself",
      np.array_equal(pr_c.raw, raw_c)
      and ((pr_c.alpha is None and alpha_c is None) or np.array_equal(pr_c.alpha, alpha_c))
      and np.array_equal(pr_c.dexels.offsets, dex_c.offsets)
      and np.array_equal(pr_c.dexels.z, dex_c.z))
cone_l.scale_pct = 90.0
check("a placement change leaves the placed raster stale",
      placed_raster(cone_l, (n_mesh, n_mesh), 4.0, 4.0) is None)

# Scaled, rotated and mirrored: still exact samples, so every canvas pixel
# is either fully covered or not at all, and the mirrored winding still
# gives consistent crossings.
lens_m = Layer(name="lens", raw=raw_s, source_kind="stl", alpha=alpha_s, path="lens.stl",
               scale_pct=90.0, rotation_deg=20.0, mirror="Vertical axis")
pm = place_stl_layer(lens_m, bic, (80, 80), 4.0, 4.0, with_dexels=True)
_, cov_m = resample_layer(lens_m, (80, 80), 4.0, 4.0)
nm = np.diff(pm.dexels.offsets)
first_m = np.full(nm.size, np.nan)
first_m[nm > 0] = pm.dexels.z[pm.dexels.offsets[:-1][nm > 0]]
cov_mm = ~np.isnan(pm.dexels.top.ravel())
check("placed raster: every pixel fully covered or not at all",
      set(np.unique(cov_m).tolist()) <= {0.0, 1.0} and cov_m.sum() > 1000)
check("mirrored placement: consistent crossings, the first one the top",
      pm.dexels.n_invalid == 0
      and np.array_equal(first_m[cov_mm], pm.dexels.top.ravel()[cov_mm]))
comp_m = to_depth(composite([lens_m], (80, 80), 4.0, 4.0, "white", background_depth=1.0),
                  "white", False)
g_m, _ = composite_gaps([lens_m], (80, 80), 4.0, 4.0, "white", comp_m, background_depth=1.0)
check("placed raster: its own dexels give the floating lens air below everywhere",
      (g_m.counts[cov_m == 1.0] > 0).mean() > 0.99)

# The lens at 99 %, placed: Undercut cuts one chain per level, now within
# one pixel of the exact shape.
lens_p = Layer(name="lens", raw=raw_s, source_kind="stl", alpha=alpha_s, path="lens.stl",
               scale_pct=99.0)
place_stl_layer(lens_p, bic, (80, 80), 4.0, 4.0, with_dexels=True)
comp_p = to_depth(composite([lens_p], (80, 80), 4.0, 4.0, "white", background_depth=1.0),
                  "white", False)
g_p, _ = composite_gaps([lens_p], (80, 80), 4.0, 4.0, "white", comp_p, background_depth=1.0)
comp_pp = np.pad(comp_p, 40, constant_values=1.0).astype(np.float32)
tp_pl = compute_undercut_toolpath(comp_pp, pad_gaps(g_p, 40, 40), tool_s, 0.5, 30.0, 10.0,
                                  40.0, 40.0, previous_result=comp_pp.copy(), origin="Center")
per_level_p = {}
for s in tp_pl.segments:
    per_level_p[s[0][2]] = per_level_p.get(s[0][2], 0) + 1
check("placed 99 % lens: one chain per level", len(per_level_p) >= 4
      and set(per_level_p.values()) == {1} and tp_pl.metadata['warnings'] == [])
check("placed 99 % lens: no tool/part collision",
      collisions(tp_pl, tool_s, 0.25, solid=lens_solid) == 0)


print("undercut toolpath: stock to leave")
tp_a = compute_undercut_toolpath(depth, gaps, tool, 0.5, 30.0, HC, SIZE_MM, SIZE_MM,
                                 previous_result=prev, extra_offset_mm=0.5)
pts_a = np.array([p for s in tp_a.segments for p in s])
# The tool grown by 0.5 mm: sphere of 3.5 about the same centre, so its tip
# is 0.5 mm below the real tip; neck 0.5 mm wider. Checked to within 0.2 mm
# (under one 0.25 mm pixel): the lip's sharp corner falls between pixel
# centres.
check("stock to leave keeps the tool 0.5 mm off (sampled, grown tool)",
      len(tp_a.segments) > 0
      and collisions(tp_a, Tool("Lollipop", 7.0, neck_diameter_mm=4.0), 0.2, dz=-0.5) == 0)
check("stock to leave reaches less far",
      np.hypot(pts_a[:, 0] - AXIS[0], pts_a[:, 1] - AXIS[1]).min() > rho.min())


print("undercut toolpath: shank wider than the neck")
tool_s = lollipop(shank_diameter_mm=8.0, neck_length_mm=2.0)
tp_s = compute_undercut_toolpath(depth, gaps, tool_s, 0.5, 30.0, HC, SIZE_MM, SIZE_MM,
                                 previous_result=prev)
check("a 2 mm neck cannot reach the undercut, which starts 3.5 mm down",
      tp_s.segments == [] and any("No undercut is reachable" in w
                                   for w in tp_s.metadata['warnings']))
tool_l = lollipop(shank_diameter_mm=8.0, neck_length_mm=4.5)
tp_l = compute_undercut_toolpath(depth, gaps, tool_l, 0.5, 30.0, HC, SIZE_MM, SIZE_MM,
                                 previous_result=prev)
zs_l = [p[2] for s in tp_l.segments for p in s]
check("a 4.5 mm neck keeps the wide shank above the cone top",
      len(zs_l) > 0 and min(zs_l) >= -4.5 - 1e-6 and max(zs_l) <= -3.5 + 1e-6)


print("undercut toolpath: unreachable and empty cases")
tool_fat = lollipop(d=6.0, neck=5.6)              # reach 0.2 mm < 1 px margin
tp_f = compute_undercut_toolpath(depth, gaps, tool_fat, 0.5, 30.0, HC, SIZE_MM, SIZE_MM,
                                 previous_result=prev)
check("a neck almost as wide as the head reaches (almost) nothing", collisions(tp_f, tool_fat, 0.15) == 0)
tp_e = compute_undercut_toolpath(depth, Gaps.empty(depth.shape), tool, 0.5, 30.0, HC,
                                 SIZE_MM, SIZE_MM, previous_result=prev)
check("no gaps: no chains, with a warning", tp_e.segments == []
      and any("no undercuts" in w for w in tp_e.metadata['warnings']))

print("undercut toolpath: open undercuts")
# The cone's gaps reach the plate at full depth (open below); the pulley's
# grooves are enclosed by the pulley itself.
for mode in ("solid", "air"):
    tp_co = compute_undercut_toolpath(depth, gaps, tool, 0.5, 30.0, HC, SIZE_MM, SIZE_MM,
                                      previous_result=prev, open_undercuts=mode)
    check(f"{mode}: an open-bottom undercut is not cut, with one warning",
          tp_co.segments == []
          and [w for w in tp_co.metadata['warnings'] if "undercut" in w]
          == ["The step's sources have no enclosed undercuts."])
    tp_pc = compute_undercut_toolpath(depth_p, gaps_p, tool_p, 0.5, 40.0, HP, SIZE_MM,
                                      SIZE_MM, previous_result=depth_p.copy(),
                                      open_undercuts=mode)
    check(f"{mode}: enclosed undercuts are cut as with \"cut\"",
          tp_pc.segments == tp_p.segments)

# Both kinds in one map: the pulley's grooves plus a floating ring with
# open air below it, far enough out that the head plunges between them.
_rr = np.hypot(_x - AXIS[0], _y - AXIS[1]).ravel()
_pc = np.flatnonzero((_rr > RP + 8.0) & (_rr < RP + 12.0))
depth_m = depth_p.copy()
depth_m.ravel()[_pc] = 0.0
_gp = gaps_p.pixel_index()
gaps_m = Gaps.from_lists(gaps_p.shape, np.r_[_gp, _pc], np.r_[gaps_p.ceil, np.full(_pc.size, 0.5)],
                         np.r_[gaps_p.floor, np.ones(_pc.size)])
_ring_m = np.flatnonzero((_rr > RP + 9.0) & (_rr < RP + 11.0))
_groove_m = np.flatnonzero((_rr > RP - 1.0) & (_rr < RP))
tp_ma = compute_undercut_toolpath(depth_m, gaps_m, tool_p, 0.5, 40.0, HP, SIZE_MM, SIZE_MM,
                                  previous_result=depth_m.copy())
check("mixed map, cut: the open ring is reached",
      tp_ma.undercut_reach.ravel()[_ring_m].any())
for mode in ("solid", "air"):
    tp_m = compute_undercut_toolpath(depth_m, gaps_m, tool_p, 0.5, 40.0, HP, SIZE_MM,
                                     SIZE_MM, previous_result=depth_m.copy(),
                                     open_undercuts=mode)
    _reach_m = tp_m.undercut_reach.ravel()
    check(f"mixed map, {mode}: the enclosed grooves are reached, the open ring not",
          len(tp_m.segments) > 0 and _reach_m[_groove_m].any()
          and not _reach_m[_ring_m].any())

# A mushroom cap of radius 10 mm over a ledge at 0.7 of full depth that
# stops 0.5 mm short of the cap's rim: the outer 0.5 mm of the air under
# the cap is open below, the rest enclosed. Taken as solid, that band walls
# the enclosed air off; taken as air, the head reaches past it.
RM = 10.0
_cap = np.flatnonzero(_rr < RM)
depth_mu = np.where(_rr < RM, 0.0, 1.0).reshape(depth.shape).astype(np.float32)
gaps_mu = Gaps.from_lists(depth.shape, _cap, np.full(_cap.size, 0.3),
                          np.where(_rr[_cap] < RM - 0.5, 0.7, 1.0))
_ledge_rim = np.flatnonzero((_rr > RM - 1.25) & (_rr < RM - 0.75))
tool_mu = Tool("Lollipop", 5.0, neck_diameter_mm=2.0)
tp_mus = compute_undercut_toolpath(depth_mu, gaps_mu, tool_mu, 0.5, 40.0, HP, SIZE_MM,
                                   SIZE_MM, previous_result=depth_mu.copy(),
                                   open_undercuts="solid")
check("mushroom, solid: the walled-off enclosed air is not cut, with a warning",
      tp_mus.segments == []
      and any("No undercut is reachable" in w for w in tp_mus.metadata['warnings']))
tp_mua = compute_undercut_toolpath(depth_mu, gaps_mu, tool_mu, 0.5, 40.0, HP, SIZE_MM,
                                   SIZE_MM, previous_result=depth_mu.copy(),
                                   open_undercuts="air")
check("mushroom, air: the head reaches the enclosed air past the open band",
      len(tp_mua.segments) > 0 and tp_mua.undercut_reach.ravel()[_ledge_rim].all())
_lv = {round(-s[0][2] / HP, 6) for s in tp_mua.segments}


def mushroom_solid(xs, ys, zs):
    rr_ = np.hypot(xs - AXIS[0], ys - AXIS[1])
    d_ = -zs / HP
    return (((rr_ <= RM) & (d_ >= 0) & (d_ <= 0.3))
            | ((rr_ <= RM - 0.5) & (d_ >= 0.7)) | (d_ > 1.0))


check("mushroom, air: no tool/part collision",
      collisions(tp_mua, tool_mu, 0.3, solid=mushroom_solid) == 0)
# The head's rim rises R above the tip, so its tip may sit below the ledge.
check("mushroom, air: only levels where the head can be in enclosed air",
      _lv and all(0.3 < v <= 0.7 + 2.5 / HP + 1e-9 for v in _lv))
# Positions within a head radius of the enclosed air, reaching a head
# radius further.
_far = np.flatnonzero(_rr > RM - 0.5 + 2 * 2.5 + 0.5)
check("mushroom, air: nothing reached far outside the cap",
      not tp_mua.undercut_reach.ravel()[_far].any())
try:
    compute_undercut_toolpath(depth_mu, gaps_mu, tool_mu, 0.5, 40.0, HP, SIZE_MM, SIZE_MM,
                              open_undercuts="skip")
    check("an unknown open_undercuts mode is refused", False)
except ValueError:
    check("an unknown open_undercuts mode is refused", True)

print("undercut toolpath: non-square pixels")
depth_ns = depth[:, :-1]                          # 240 x 239 px over 59.75 x 60 mm
pix = gaps.pixel_index()
keep = pix % N_PX < N_PX - 1
r_, c_ = pix[keep] // N_PX, pix[keep] % N_PX
gaps_ns = Gaps.from_lists(depth_ns.shape, r_ * (N_PX - 1) + c_, gaps.ceil[keep],
                          gaps.floor[keep])
tp_ns = compute_undercut_toolpath(depth_ns, gaps_ns, tool, 1.0, 30.0, HC,
                                  SIZE_MM * (N_PX - 1) / N_PX, SIZE_MM,
                                  previous_result=depth_ns.copy())
check("non-square pixels still produce chains", len(tp_ns.segments) > 0)
check("non-square pixels: no tool/part collision", collisions(tp_ns, tool, 0.25) == 0)
check("non-square pixels: undercut_reach on the input grid",
      tp_ns.undercut_reach.shape == depth_ns.shape and tp_ns.undercut_reach.any())


print("undercut toolpath: open stretches under a narrow ledge")
# A block with a 4 mm wide ledge on its +x face: every ring under the ledge
# is an open stretch along y, ending in clear sky on both sides.
_LS, _LP, _LH = 40.0, 10.0, 10.0
_ln = int(_LS * _LP)
_lr, _lc = np.mgrid[0:_ln, 0:_ln]
_lx, _ly = _lc / _LP, (_ln - 1 - _lr) / _LP
_lblock = (_lx >= 10) & (_lx <= 25) & (_ly >= 10) & (_ly <= 30)
_lledge = (_lx > 25) & (_lx <= 29) & (_ly >= 18) & (_ly <= 22)
depth_l = np.where(_lblock | _lledge, 0.0, 1.0).astype(np.float32)
_pix = np.flatnonzero(_lledge.ravel())
gaps_l = Gaps.from_lists((_ln, _ln), _pix, np.full(_pix.size, 0.1), np.ones(_pix.size))
tool_l2 = lollipop(neck=2.0)


def ledge_solid(xs, ys, zs):
    b = (xs >= 10) & (xs <= 25) & (ys >= 10) & (ys <= 30)
    l = (xs > 25) & (xs <= 29) & (ys >= 18) & (ys <= 22)
    return (zs < -_LH) | (b & (zs <= 0)) | (l & (zs <= 0) & (zs >= -1.0))


def ledge_path(cd, **kw):
    return compute_undercut_toolpath(depth_l, gaps_l, tool_l2, 1.0, 5.0, _LH, _LS, _LS,
                                     previous_result=depth_l.copy(), cut_direction=cd, **kw)


tp_le = ledge_path("Either")
_n_lev = len({s[0][2] for s in tp_le.segments})
check("Either: stretches run back and forth, one chain per level",
      _n_lev > 1 and len(tp_le.segments) == _n_lev)
check("Either: no tool/part collision", collisions(tp_le, tool_l2, 0.15, solid=ledge_solid) == 0)
tp_lc0 = ledge_path("Climb")
check("Climb, default feeds: a retract is cheaper than going back",
      len(tp_lc0.segments) > 3 * _n_lev)
tp_lc = ledge_path("Climb", z_safe=10.0, feed_rapid=1500.0)
check("Climb, slow rapid: goes back instead of retracting",
      len(tp_lc.segments) < len(tp_lc0.segments) // 2)
check("Climb, slow rapid: no tool/part collision",
      collisions(tp_lc, tool_l2, 0.15, solid=ledge_solid) == 0)
# Climb keeps the block (-x) on the right, so cuts under the ledge run -y.
# Every other move across the ledge's middle (y = 20) -- a move back or a
# link to the next stretch, slanted or not -- crosses it at least half a
# step-over (0.15 mm) further out than the cut before it, so it never cuts
# the next ring's material ahead of that ring.
_clear_ok, _n_back = True, 0
for s in tp_lc.segments:
    a = np.array(s)
    last_cut_x = None
    for p, q in zip(a[:-1], a[1:]):
        if not min(p[1], q[1]) < 20.0 < max(p[1], q[1]):
            continue
        x20 = p[0] + (q[0] - p[0]) * (20.0 - p[1]) / (q[1] - p[1])
        if q[1] < p[1] and abs(q[0] - p[0]) <= 0.2:
            last_cut_x = x20
        elif last_cut_x is not None:
            _n_back += 1
            _clear_ok &= x20 >= last_cut_x + 0.15 - 0.03
check("Climb: moves back and links keep half a step-over from the wall just cut",
      _n_back > 0 and _clear_ok)


print("undercut toolpath: links onto a longer stretch")
# A straight ledge along the whole wall whose gap is enclosed only in a fan
# that widens toward the wall, open below elsewhere; with Open undercuts
# "air" every stretch is cut only where the head reaches enclosed air, so
# each one nearer the wall is longer at both ends. A straight link from one
# stretch's end to the next one's start would run along the band the next
# stretch cuts; every move against the cut direction stays outside it.
_fledge = (_lx > 25) & (_lx <= 31) & (_ly >= 5) & (_ly <= 35)
_fblock = (_lx >= 10) & (_lx <= 25) & (_ly >= 5) & (_ly <= 35)
_fenc = _fledge & (np.abs(_ly - 20.0) <= 2.0 + (31.0 - _lx) * 2.0)
depth_f = np.where(_fblock | _fledge, 0.0, 1.0).astype(np.float32)
_pix = np.flatnonzero(_fledge.ravel())
gaps_f = Gaps.from_lists((_ln, _ln), _pix, np.full(_pix.size, 0.1),
                         np.where(_fenc.ravel()[_pix], 0.8, 1.0))
tp_f = compute_undercut_toolpath(depth_f, gaps_f, tool_l2, 1.0, 5.0, _LH, _LS, _LS,
                                 previous_result=depth_f.copy(), cut_direction="Climb",
                                 open_undercuts="air", z_safe=10.0, feed_rapid=1500.0)
_n_back, _clear_ok = 0, True
for s in tp_f.segments:
    a = np.array(s)
    last_cut_x = None
    for p, q in zip(a[:-1], a[1:]):
        if not min(p[1], q[1]) < 20.0 < max(p[1], q[1]):
            continue
        x20 = p[0] + (q[0] - p[0]) * (20.0 - p[1]) / (q[1] - p[1])
        if q[1] < p[1] and abs(q[0] - p[0]) <= 0.2:
            last_cut_x = x20
        elif last_cut_x is not None:
            _n_back += 1
            _clear_ok &= x20 >= last_cut_x + 0.15 - 0.03
check("growing stretches: links never cut ahead of the next stretch",
      _n_back > 0 and _clear_ok)
check("growing stretches: fewer chains than stretches",
      len(tp_f.segments) < 2 * len({s[0][2] for s in tp_f.segments}))


print("undercut toolpath: going back stays in one undercut region")
# Two blocks 12 mm apart, each with a narrow ledge on its +x face: two
# undercut regions in one window. Going back pays off at this rapid, but
# never along the other region's stretches, so the regions are cut one after
# the other, each top-down: the depth rises once, between them.
_TS = 50.0
_tn = int(_TS * _LP)
_tr, _tc = np.mgrid[0:_tn, 0:_tn]
_tx, _ty = _tc / _LP, (_tn - 1 - _tr) / _LP
_tblocks = (_tx >= 10) & (_tx <= 25) & (((_ty >= 5) & (_ty <= 20)) | ((_ty >= 32) & (_ty <= 47)))
_tledges = (_tx > 25) & (_tx <= 29) & (((_ty >= 14) & (_ty <= 18)) | ((_ty >= 34) & (_ty <= 38)))
depth_2 = np.where(_tblocks | _tledges, 0.0, 1.0).astype(np.float32)
_pix = np.flatnonzero(_tledges.ravel())
gaps_2 = Gaps.from_lists((_tn, _tn), _pix, np.full(_pix.size, 0.1), np.ones(_pix.size))
tp_2 = compute_undercut_toolpath(depth_2, gaps_2, tool_l2, 1.0, 5.0, _LH, _TS, _TS,
                                 previous_result=depth_2.copy(), cut_direction="Climb",
                                 z_safe=20.0, feed_rapid=1500.0)
_z2 = [s[0][2] for s in tp_2.segments]
check("two regions: cut one after the other, each top-down",
      len(_z2) > 2 and sum(b > a + 1e-9 for a, b in zip(_z2, _z2[1:])) == 1)
# Between the regions the move rises at the chain's end to the next
# region's top level, then runs to above its start; a move from one ledge's
# chain to the next level's start would cross a block, so it retracts.
_pairs_2 = list(zip(tp_2.segments, tp_2.segments[1:]))


def _touch(a, b):
    return abs(a[-1][0] - b[0][0]) < 1e-4 and abs(a[-1][1] - b[0][1]) < 1e-4


def _crosses_block(a, b):
    p, q = np.array(a[-1][:2]), np.array(b[0][:2])
    xy = p + (q - p) * np.linspace(0.0, 1.0, 200)[:, None]
    c = np.clip(np.rint(xy[:, 0] * _LP).astype(int), 0, _tn - 1)
    r = np.clip(np.rint(_tn - 1 - xy[:, 1] * _LP).astype(int), 0, _tn - 1)
    return bool((depth_2[r, c] * _LH < -max(a[-1][2], b[0][2])).any())


_rise = [(a, b) for a, b in _pairs_2 if b[0][2] > a[0][2] + 1e-9]
check("two regions: the move between them rises at the chain's end first",
      len(_rise) == 1 and _touch(*_rise[0])
      and abs(_rise[0][0][-2][2] - _rise[0][1][0][2]) < 1e-9
      and np.hypot(_rise[0][0][-2][0] - _rise[0][0][-3][0],
                   _rise[0][0][-2][1] - _rise[0][0][-3][1]) < 1e-9)
_crossing = [(a, b) for a, b in _pairs_2 if _crosses_block(a, b)]
check("a level change whose move would cross the part retracts",
      len(_crossing) > 0 and not any(_touch(a, b) for a, b in _crossing))
# Chains are built region by region: with Either, each region's stretches
# at one level form one chain, although the window holds both regions.
tp_2e = compute_undercut_toolpath(depth_2, gaps_2, tool_l2, 1.0, 5.0, _LH, _TS, _TS,
                                  previous_result=depth_2.copy(), cut_direction="Either")
check("two regions, Either: one chain per region and level",
      len(tp_2e.segments) == 2 * len({s[0][2] for s in tp_2e.segments}))


print("undercut toolpath: Z range")
tp_zf = compute_undercut_toolpath(depth, gaps, tool, 0.5, 30.0, HC, SIZE_MM, SIZE_MM,
                                  previous_result=prev, z_range=(0.0, 1.0))
check("full Z range gives the default chains", tp_zf.segments == tp.segments)
_zall = sorted({round(-p[2] / HC, 6) for s in tp.segments for p in s})
_zlo, _zhi = _zall[0] + 0.5 * (_zall[-1] - _zall[0]) / 2, _zall[-1] - 0.25 * (_zall[-1] - _zall[0])
tp_zb = compute_undercut_toolpath(depth, gaps, tool, 0.5, 30.0, HC, SIZE_MM, SIZE_MM,
                                  previous_result=prev, z_range=(_zlo, _zhi))
_zb = sorted({round(-p[2] / HC, 6) for s in tp_zb.segments for p in s})
check("a Z band keeps only the levels inside it",
      len(tp_zb.segments) > 0 and _zlo < _zb[0] and _zb[-1] <= _zhi + 1e-6
      and len(_zb) < len(_zall))
check("the band's floor is a level", abs(_zb[-1] - _zhi) < 1e-6)
tp_z1 = compute_undercut_toolpath(depth, gaps, tool, 0.5, 30.0, HC, SIZE_MM, SIZE_MM,
                                  previous_result=prev, z_range=(_zall[-1], _zall[-1]))
_z1 = sorted({round(-p[2] / HC, 6) for s in tp_z1.segments for p in s})
check("min == max cuts that single level",
      len(tp_z1.segments) > 0 and len(_z1) == 1 and abs(_z1[0] - _zall[-1]) < 1e-6)


print("undercut toolpath: pixel-thin overhang on a wall")
# A frame (stock top) beside a bar 10.5 mm deep. One pixel of the frame's
# edge sticks out over the bar with air below it from 1.4 mm down to the
# bar: a frame wall leaning out a hair where a bar meets it, as a faceted
# mesh gives it. At 6 mm the 10 mm Lollipop's rim lies at 1 mm, in the
# solid above that air, so the pixel's gap gives the tool no room, but it
# makes positions beside the wall less blocked than a plunge does; at 9 mm
# the rim lies at 4 mm, inside that air. A mushroom elsewhere has
# undercuts, so no level is skipped.
_wn, _wppm, _wmd = 300, 5.0, 26.0
depth_w = np.ones((_wn, _wn), np.float32)
depth_w[:, 150:] = 0.404
depth_w[:, 201:] = 0.0
depth_w[150, 200] = 0.0
depth_w[20:60, 20:60] = 0.0
_cap = np.zeros((_wn, _wn), bool)
_cap[20:60, 20:60] = True
_cap[35:45, 35:45] = False
_pix_c = np.flatnonzero(_cap.ravel())
gaps_w = Gaps.from_lists((_wn, _wn), np.r_[150 * _wn + 200, _pix_c],
                         np.r_[0.054, np.full(_pix_c.size, 0.03)],
                         np.r_[0.404, np.full(_pix_c.size, 0.95)])
tool_w = Tool("Lollipop", 10.0, neck_diameter_mm=6.0, neck_length_mm=30.0)
tp_w = compute_undercut_toolpath(depth_w, gaps_w, tool_w, 3.0, 66.0, _wmd,
                                 _wn / _wppm, _wn / _wppm, cut_direction="Climb",
                                 open_undercuts="air", previous_result=depth_w.copy())
# The same overhang along a whole stretch of wall, the wall's edge pixels
# all holding the air: a line one column wide, narrower than the default
# Min. overhang width of 2 px, so it is taken as solid. With a width of 1
# it stays, and at 6 mm the rim is still above it. Two columns wide, it is
# air at the default width.
depth_wl = depth_w.copy()
depth_wl[100:200, 200] = 0.0
_pix_l = np.arange(100, 200) * _wn + 200
gaps_wl = Gaps.from_lists((_wn, _wn), np.r_[_pix_l, _pix_c],
                          np.r_[np.full(_pix_l.size, 0.054), np.full(_pix_c.size, 0.03)],
                          np.r_[np.full(_pix_l.size, 0.404), np.full(_pix_c.size, 0.95)])
tp_wl = compute_undercut_toolpath(depth_wl, gaps_wl, tool_w, 3.0, 66.0, _wmd,
                                  _wn / _wppm, _wn / _wppm, cut_direction="Climb",
                                  open_undercuts="air", previous_result=depth_wl.copy())
tp_wl1 = compute_undercut_toolpath(depth_wl, gaps_wl, tool_w, 3.0, 66.0, _wmd,
                                   _wn / _wppm, _wn / _wppm, cut_direction="Climb",
                                   open_undercuts="air", previous_result=depth_wl.copy(),
                                   min_overhang_px=1)
depth_w2 = depth_wl.copy()
depth_w2[100:200, 199] = 0.0
_pix_2 = np.r_[_pix_l, _pix_l - 1]
gaps_w2 = Gaps.from_lists((_wn, _wn), np.r_[_pix_2, _pix_c],
                          np.r_[np.full(_pix_2.size, 0.054), np.full(_pix_c.size, 0.03)],
                          np.r_[np.full(_pix_2.size, 0.404), np.full(_pix_c.size, 0.95)])
tp_w2 = compute_undercut_toolpath(depth_w2, gaps_w2, tool_w, 3.0, 66.0, _wmd,
                                  _wn / _wppm, _wn / _wppm, cut_direction="Climb",
                                  open_undercuts="air", previous_result=depth_w2.copy())

def _w_at(seg, z, near_wall):
    a = np.array(seg)
    if abs(a[0][2] + z) > 1e-6:
        return False
    cols = a[:, 0] * _wppm
    return bool(np.any(np.abs(cols - 200) < 40) if near_wall else np.all(cols < 100))


check("pixel-thin overhang, lone column: nothing cut along the wall at any level",
      not any(_w_at(s, z, True) for s in tp_w.segments
              for z in (6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 26.0)))
check("pixel-thin overhang along the wall: nothing cut along it at any level",
      not any(_w_at(s, z, True) for s in tp_wl.segments
              for z in (6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 26.0)))
check("min. overhang width 1: nothing cut along the wall where the head can't reach it",
      not any(_w_at(s, 6.0, True) for s in tp_wl1.segments))
check("min. overhang width 1: cut where the rim reaches into it",
      any(_w_at(s, 9.0, True) for s in tp_wl1.segments))
check("an overhang two pixels wide is cut at the default width",
      any(_w_at(s, 9.0, True) for s in tp_w2.segments))
check("pixel-thin overhang: the mushroom is still cut at every level from 9 mm down",
      all(any(_w_at(s, z, False) for s in tp_w.segments)
          for z in (9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 26.0)))

# The frame wall's edge column leaning over air open below: a bar 1 mm wide
# along the wall, its top at the frame's 10.5 mm, air below it from 15.6 mm
# down through the stock, and in the wall's edge column a sliver of air
# from 15.6 to 24.2 mm with solid below it -- enclosed, beside the bar's
# wide open air. With Open undercuts "Skip, back already cut" only enclosed
# air is cut, so the sliver must be wide among enclosed air alone; among all
# air, the open air beside it makes it look wide, and the rim is cut along
# the wall at 24 and 26 mm.
depth_wa = np.ones((_wn, _wn), np.float32)
depth_wa[60:240, 196:201] = 0.404
depth_wa[:, 201:] = 0.0
depth_wa[20:60, 20:60] = 0.0
_open_a = np.zeros((_wn, _wn), bool)
_open_a[60:240, 196:201] = True
_pix_o = np.flatnonzero(_open_a.ravel())
_pix_s = np.arange(100, 200) * _wn + 201
gaps_wa = Gaps.from_lists((_wn, _wn), np.r_[_pix_c, _pix_o, _pix_s],
                          np.r_[np.full(_pix_c.size, 0.03), np.full(_pix_o.size, 0.6),
                                np.full(_pix_s.size, 0.6)],
                          np.r_[np.full(_pix_c.size, 0.95), np.full(_pix_o.size, 1.0),
                                np.full(_pix_s.size, 0.93)])
_wa = {ou: compute_undercut_toolpath(depth_wa, gaps_wa, tool_w, 3.0, 66.0, _wmd,
                                     _wn / _wppm, _wn / _wppm, cut_direction="Climb",
                                     open_undercuts=ou, previous_result=depth_wa.copy())
       for ou in ("air", "solid")}
check("enclosed sliver beside air open below: nothing cut along the wall (Skip modes)",
      not any(_w_at(s, z, True) for tp in _wa.values() for s in tp.segments
              for z in (12.0, 15.0, 18.0, 21.0, 24.0, 26.0)))
check("enclosed sliver beside air open below: the mushroom is still cut",
      all(any(_w_at(s, z, False) for s in tp.segments)
          for tp in _wa.values() for z in (9.0, 18.0, 26.0)))
_, _g_cut = prepare_gaps(depth_wa, gaps_wa, 2, "cut")
_, _g_air = prepare_gaps(depth_wa, gaps_wa, 2, "air")
check("prepare_gaps: Cut keeps the sliver, wide among all air; Skip modes drop it",
      _g_cut.counts[150, 201] == 1 and _g_air.counts[150, 201] == 0
      and _g_air.counts[150, 198] == 1)

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILED: {FAILURES}")
    sys.exit(1)
print("all ok")
