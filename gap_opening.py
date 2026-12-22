"""Morphological opening of undercut gaps, depth by depth (no Tk code).

open_gaps(gaps, width) keeps the air of a column at a depth only where a
width x width block of columns around it all hold air at that depth: the
opening of every horizontal slice of the air below the top surface by a
square, done exactly on each column's (ceil, floor) intervals, not on
sampled depths. Air narrower than the block -- a faceted wall leaning out a
few hundredths of a mm, a blade along a crease, which only some pixel
centres land in -- is taken as solid; wider air keeps its shape. The result
is a subset of the input's air, so it can only cost cuts, never gouge.

wide_gaps(gaps, width), what the Undercut step uses, keeps every gap any of
whose air the opening keeps, whole, and drops the rest: an overhang keeps
the thin air at its edges, which the opening trims at whatever depths the
grid places too few columns under it.

The opening is separable: the erosion intersects each block's columns row
by row and then column by column, the dilation joins the blocks around each
column the same way. Rows run in bands, each with the halo of width - 1 rows
the opening reads around it, sized so a band's intermediate interval lists
stay within _BAND_WORDS. With numba installed, every pass is a compiled
parallel kernel; otherwise a numpy version on padded per-pixel slots does the
same, slower and in smaller bands. Both give the same intervals.
"""
import numpy as np

USE_NUMBA = True          # the compiled kernel when numba is installed
_kernels = None           # compiled on first use; False once numba is found missing
# 8-byte words a band's passes may hold for its interval lists (offsets and
# both ends): about 64 MB, whatever the canvas size.
_BAND_WORDS = 8 << 20
# Per-pixel slots the numpy version may hold per band: each slot carries
# several hundred bytes of sort and scatter temporaries.
_NUMPY_BAND_SLOTS = 1 << 17


def _get_kernels():
    global _kernels
    if _kernels is None:
        try:
            import numba
        except ImportError:
            _kernels = False
            return _kernels

        @numba.njit(cache=True)
        def _sweep(off, lo, hi, in_H, in_W, r, c, w, axis, sign, need, ez, et,
                   out_lo, out_hi, start_at, fill):
            """Gather the intervals of the w source columns of output (r, c)
            -- (r + sign * i, c) for axis 0, (r, c + sign * i) for axis 1 --
            and return how many stretches at least *need* of them cover;
            write them from start_at when *fill*."""
            n = 0
            for i in range(w):
                rr = r + sign * i if axis == 0 else r
                cc = c if axis == 0 else c + sign * i
                if rr < 0 or rr >= in_H or cc < 0 or cc >= in_W:
                    continue
                p = rr * in_W + cc
                for k in range(off[p], off[p + 1]):
                    ez[n] = lo[k]
                    et[n] = 1
                    n += 1
                    ez[n] = hi[k]
                    et[n] = -1
                    n += 1
            # Insertion sort by depth, a start before an end at the same
            # depth: touching stretches join, and an end meeting a start
            # gives no stretch of zero length below.
            for a in range(1, n):
                z, t = ez[a], et[a]
                b = a - 1
                while b >= 0 and (ez[b] > z or (ez[b] == z and et[b] < t)):
                    ez[b + 1] = ez[b]
                    et[b + 1] = et[b]
                    b -= 1
                ez[b + 1] = z
                et[b + 1] = t
            m = 0
            cnt = 0
            start = 0.0
            for e in range(n):
                before = cnt >= need
                cnt += et[e]
                after = cnt >= need
                if after and not before:
                    start = ez[e]
                elif before and not after and ez[e] > start:
                    if fill:
                        out_lo[start_at + m] = start
                        out_hi[start_at + m] = ez[e]
                    m += 1
            return m

        @numba.njit(parallel=True, cache=True)
        def _pass(off, lo, hi, in_H, in_W, out_H, out_W, w, axis, sign, need,
                  kmax, out_off, out_lo, out_hi, fill):
            """One separable pass over every output pixel: counts into
            out_off[1:] when not *fill*, else the stretches at out_off."""
            for rp in numba.prange(out_H):
                r = np.int64(rp)        # prange's index is unsigned
                ez = np.empty(2 * w * kmax, np.float64)
                et = np.empty(2 * w * kmax, np.int8)
                for c in range(out_W):
                    q = r * out_W + c
                    m = _sweep(off, lo, hi, in_H, in_W, r, c, w, axis, sign, need,
                               ez, et, out_lo, out_hi, out_off[q], fill)
                    if not fill:
                        out_off[q + 1] = m

        _kernels = _pass
    return _kernels


def _numba_pass(off, lo, hi, in_shape, out_shape, w, axis, sign, need):
    """(off, lo, hi) of one pass on *out_shape* (see _pass)."""
    from grey_morphology import _numba_lock
    kern = _get_kernels()
    in_H, in_W = in_shape
    out_H, out_W = out_shape
    kmax = max(int(np.diff(off).max()) if off.size > 1 else 0, 1)
    out_off = np.zeros(out_H * out_W + 1, np.int64)
    empty = np.zeros(0, np.float64)
    with _numba_lock:
        kern(off, lo, hi, in_H, in_W, out_H, out_W, w, axis, sign, need, kmax,
             out_off, empty, empty, False)
        np.cumsum(out_off, out=out_off)
        out_lo = np.empty(int(out_off[-1]), np.float64)
        out_hi = np.empty(int(out_off[-1]), np.float64)
        kern(off, lo, hi, in_H, in_W, out_H, out_W, w, axis, sign, need, kmax,
             out_off, out_lo, out_hi, True)
    return out_off, out_lo, out_hi


def _numba_open_band(off, lo, hi, shape, w):
    """The opened intervals of a band of *shape* (rows x W), as CSR."""
    H, W = shape
    Ha, Wa = H - w + 1, W - w + 1           # block anchors
    a = _numba_pass(off, lo, hi, (H, W), (H, Wa), w, 1, 1, w)
    a = _numba_pass(*a, (H, Wa), (Ha, Wa), w, 0, 1, w)
    a = _numba_pass(*a, (Ha, Wa), (H, Wa), w, 0, -1, 1)
    return _numba_pass(*a, (H, Wa), (H, W), w, 1, -1, 1)


# ── numpy version ─────────────────────────────────────────────────────────

def _dense(off, lo, hi, shape):
    """(C, F) of shape (H, W, K): each pixel's intervals in its first slots,
    the others empty (C = +inf, F = -inf)."""
    H, W = shape
    cnt = np.diff(off)
    K = max(int(cnt.max()) if cnt.size else 0, 1)
    C = np.full((H * W, K), np.inf)
    F = np.full((H * W, K), -np.inf)
    pix = np.repeat(np.arange(H * W), cnt)
    rank = np.arange(pix.size) - off[pix]
    C[pix, rank] = lo
    F[pix, rank] = hi
    return C.reshape(H, W, K), F.reshape(H, W, K)


def _cover(Cs, Fs, need):
    """Per pixel, the stretches at least *need* of the interval sets
    (Cs[i], Fs[i]) cover: the slot form of _sweep."""
    C = np.concatenate(Cs, -1)
    F = np.concatenate(Fs, -1)
    shp = C.shape[:-1]
    z = np.concatenate([C, F], -1)
    t = np.concatenate([np.ones(C.shape, np.int8), -np.ones(F.shape, np.int8)], -1)
    t = np.where(np.isfinite(z), t, 0).astype(np.int8)
    z = np.where(np.isfinite(z), z, np.inf)
    # by depth, a start before an end at the same depth
    o = np.lexsort((-t, z), axis=-1)
    z = np.take_along_axis(z, o, -1)
    t = np.take_along_axis(t, o, -1)
    cnt = np.cumsum(t, -1, dtype=np.int64)
    prev = np.concatenate([np.zeros(shp + (1,), np.int64), cnt[..., :-1]], -1)
    starts = (cnt >= need) & (prev < need)
    ends = (cnt < need) & (prev >= need)
    k = int(max(starts.sum(-1).max() if starts.size else 0, 1))
    Co = np.full(shp + (k,), np.inf)
    Fo = np.full(shp + (k,), -np.inf)
    rank_s = np.cumsum(starts, -1) - 1
    rank_e = np.cumsum(ends, -1) - 1
    idx = np.nonzero(starts)
    Co[idx[:-1] + (rank_s[idx],)] = z[idx]
    idx = np.nonzero(ends)
    Fo[idx[:-1] + (rank_e[idx],)] = z[idx]
    keep = Fo > Co                          # drops stretches of zero length
    return np.where(keep, Co, np.inf), np.where(keep, Fo, -np.inf)


def _numpy_open_band(off, lo, hi, shape, w):
    H, W = shape
    C, F = _dense(off, lo, hi, shape)
    # erosion: rows, then columns
    C, F = _cover([C[:, j:W - w + 1 + j] for j in range(w)],
                  [F[:, j:W - w + 1 + j] for j in range(w)], w)
    C, F = _cover([C[i:H - w + 1 + i] for i in range(w)],
                  [F[i:H - w + 1 + i] for i in range(w)], w)

    # dilation: columns, then rows; anchors outside the band hold no air
    def shifted(A, v, axis):
        pad = [(0, 0)] * A.ndim
        pad[axis] = (w - 1, w - 1)
        P = np.pad(A, pad, constant_values=v)
        n = A.shape[axis] + w - 1
        return [np.take(P, np.arange(w - 1 - i, w - 1 - i + n), axis=axis)
                for i in range(w)]
    C, F = _cover(shifted(C, np.inf, 0), shifted(F, -np.inf, 0), 1)
    C, F = _cover(shifted(C, np.inf, 1), shifted(F, -np.inf, 1), 1)
    C = C.reshape(H * W, -1)
    F = F.reshape(H * W, -1)
    ok = C < F
    out_off = np.zeros(H * W + 1, np.int64)
    np.cumsum(ok.sum(-1), out=out_off[1:])
    return out_off, C[ok], F[ok]


# ── driver ────────────────────────────────────────────────────────────────

def _bands(offsets, H, W, w, numba_path):
    """Output row ranges [r0, r1): each band, with its halo, keeps its
    passes' intervals within the budget."""
    per_row = np.diff(offsets[::W][:H + 1]) if H else np.zeros(0, np.int64)
    if numba_path:
        # offsets and both ends of every pass's intervals
        cost = W + 2 * per_row
        budget = _BAND_WORDS // 4
    else:
        cnt = np.diff(offsets)
        k = max(int(cnt.max()) if cnt.size else 0, 1)
        cost = np.full(H, W * k * w * w, np.int64)
        budget = _NUMPY_BAND_SLOTS
    bands, r0, acc = [], 0, 0
    for r in range(H):
        acc += int(cost[r])
        if acc > budget and r > r0:
            bands.append((r0, r))
            r0, acc = r, int(cost[r])
    bands.append((r0, H))
    return bands


def open_gaps(gaps, width):
    """*gaps* opened depth by depth by a *width* x *width* block of columns
    (see the module docstring). A width of 1 or less returns *gaps* itself."""
    from layers import Gaps
    w = int(width)
    if w <= 1 or gaps.floor.size == 0:
        return gaps
    H, W = gaps.shape
    if H < w or W < w:
        return Gaps.empty(gaps.shape)
    kern = _get_kernels() if USE_NUMBA else False
    open_band = _numba_open_band if kern else _numpy_open_band
    offsets = np.zeros(H * W + 1, np.int64)
    los, his = [], []
    base = 0
    for r0, r1 in _bands(gaps.offsets, H, W, w, bool(kern)):
        a, b = max(r0 - w + 1, 0), min(r1 + w - 1, H)
        i0, i1 = gaps.offsets[a * W], gaps.offsets[b * W]
        off = gaps.offsets[a * W:b * W + 1] - i0
        o_off, o_lo, o_hi = open_band(off, gaps.ceil[i0:i1], gaps.floor[i0:i1],
                                      (b - a, W), w)
        # the band's own rows of the band's output
        k0, k1 = o_off[(r0 - a) * W], o_off[(r1 - a) * W]
        offsets[r0 * W + 1:r1 * W + 1] = o_off[(r0 - a) * W + 1:(r1 - a) * W + 1] - k0 + base
        los.append(o_lo[k0:k1])
        his.append(o_hi[k0:k1])
        base += int(k1 - k0)
    ceil = np.concatenate(los) if los else np.zeros(0)
    floor = np.concatenate(his) if his else np.zeros(0)
    if (np.array_equal(offsets, gaps.offsets) and np.array_equal(ceil, gaps.ceil)
            and np.array_equal(floor, gaps.floor)):
        return gaps                          # nothing narrower than the block
    return Gaps(gaps.shape, offsets, ceil, floor)


def wide_mask(gaps, width):
    """Per gap of *gaps*, whether it belongs, at some depth, to air at least
    *width* x *width* columns wide: whether open_gaps leaves any of it. None
    when every gap does (a width of 1 or less included)."""
    opened = open_gaps(gaps, width)
    if opened is gaps:
        return None
    pix = gaps.pixel_index()
    cnt = np.diff(opened.offsets)
    keep = np.zeros(pix.size, bool)
    for k in range(int(cnt.max()) if cnt.size else 0):
        has = k < cnt[pix]
        j = np.where(has, opened.offsets[pix] + k, 0)
        keep |= has & (opened.ceil[j] < gaps.floor) & (opened.floor[j] > gaps.ceil)
    return None if keep.all() else keep


def subset(gaps, keep):
    """*gaps* with only the gaps where *keep* (one bool per gap) is True;
    *gaps* itself for a keep of None."""
    from layers import Gaps
    if keep is None or keep.all():
        return gaps
    H, W = gaps.shape
    offsets = np.zeros(H * W + 1, np.int64)
    np.cumsum(np.bincount(gaps.pixel_index()[keep], minlength=H * W), out=offsets[1:])
    return Gaps(gaps.shape, offsets, gaps.ceil[keep], gaps.floor[keep])


def wide_gaps(gaps, width, enclosed=None):
    """The gaps of *gaps* that, at some depth, belong to air at least
    *width* x *width* columns wide (wide_mask). Each is kept whole, so an
    overhang keeps the thin air at its top and bottom edges, which a
    slice-by-slice opening would trim away at whatever depths the grid
    places it on fewer columns; air thin at every depth -- a wall leaning
    out a hair -- is dropped. With *enclosed* (one bool per gap), those
    gaps must be that wide among the enclosed gaps alone, the others among
    all: a sliver of enclosed air beside wide air open below is dropped too.
    A width of 1 or less returns *gaps* itself."""
    keep = wide_mask(gaps, width)
    if enclosed is not None and enclosed.any() and width > 1:
        idx = np.flatnonzero(enclosed)
        keep_e = wide_mask(subset(gaps, enclosed), width)
        if keep is None:
            keep = np.ones(gaps.floor.size, bool)
        keep[idx] = True if keep_e is None else keep_e
    return subset(gaps, keep)
