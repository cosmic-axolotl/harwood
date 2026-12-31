"""StarFinder's small array routines: boxes, overlaps, maxima, areas and widths.

Each function is the IDL routine of the same name (sub_array.pro, array_overlap.pro, ...),
with IDL's x and y: x is the column, y the row, and an array is indexed [y, x]. Bounds are
inclusive, as IDL's are.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from . import idl
from .idl import F4


def array_overlap(size1, size2, r1, r2):
    """ARRAY_OVERLAP: the bounds, in each array, of where Array2 placed with its pixel r2 on
    Array1's pixel r1 overlaps it -> lx1, ux1, ly1, uy1, lx2, ux2, ly2, uy2."""
    def bounds(p1, p2, s1, s2):
        lo = min(max(p1 - p2, 0), s1 - 1)
        up = min(max(p1 + s2 - p2 - 1, 0), s1 - 1)
        return int(lo), int(up)

    lx1, ux1 = bounds(r1[0], r2[0], size1[0], size2[0])
    ly1, uy1 = bounds(r1[1], r2[1], size1[1], size2[1])
    lx2, ux2 = bounds(r2[0], r1[0], size2[0], size1[0])
    ly2, uy2 = bounds(r2[1], r1[1], size2[1], size1[1])
    return lx1, ux1, ly1, uy1, lx2, ux2, ly2, uy2


def dims(a):
    """SIZE52(a, /DIM) for an image: [nx, ny]."""
    return [a.shape[1], a.shape[0]]


def get_max(a):
    """GET_MAX: [x, y] of the first largest pixel."""
    k = int(np.argmax(a))
    return [k % a.shape[1], k // a.shape[1]]


def sub_array(a, bx, by=None, reference=None):
    """SUB_ARRAY: the box of bx x by pixels centred on Reference (the maximum by default),
    cut where it meets the edge -> (box, lx, ux, ly, uy)."""
    if by is None:
        by = bx
    r = get_max(a) if reference is None or len(reference) != 2 else reference
    bsize = [idl.iround(bx), idl.iround(by)]
    lx, ux, ly, uy, *_ = array_overlap(dims(a), bsize, [idl.iround(r[0]), idl.iround(r[1])],
                                       [bsize[0] // 2, bsize[1] // 2])
    return a[ly:uy + 1, lx:ux + 1], lx, ux, ly, uy


def extend_array(a, s0=None, s1=None, no_off=False, pow2=False):
    """EXTEND_ARRAY: Array in a larger array of zeros, centred (offset (s - size + 1) / 2)
    or at the origin with /NO_OFF -> (array, offset [x, y])."""
    a = np.asarray(a)
    if a.ndim != 2:
        return a, [0, 0]
    sx, sy = a.shape[1], a.shape[0]
    if s0 is None and not pow2:
        return a, [0, 0]
    if s1 is None:
        s1 = s0
    if pow2:
        s0, s1 = sx, sy
        lx = log2(s0)
        if 2 ** lx != s0:
            s0 = 2 ** (lx + 1)
        ly = log2(s1)
        if 2 ** ly != s1:
            s1 = 2 ** (ly + 1)
    s0, s1 = int(s0), int(s1)
    if (s0 == sx and s1 == sy) or s0 < sx or s1 < sy:
        return a, [0, 0]
    if no_off:
        o = [0, 0]
    else:
        o = [s0 - sx, s1 - sy]
        o = [(v + v % 2) // 2 for v in o]
    out = np.zeros((s1, s0), dtype=a.dtype)
    out[o[1]:o[1] + sy, o[0]:o[0] + sx] = a
    return out, o


def log2(n):
    """LOG2: StarFinder's integer logarithm (1 for n <= 3)."""
    n = int(n)
    return 1 if n // 2 <= 1 else 1 + log2(n // 2)


def sampling_grid(n, dx):
    """SAMPLING_GRID: n points dx apart, the first at dx/2 -> (x, lx, ux)."""
    dx = F4(dx)
    x = idl.findgen(n) * dx + dx / F4(2)
    return x, x.min() - dx / F4(2), x.max() + dx / F4(2)


def subs_to_coord(subs, n_columns):
    s = np.asarray(idl.iround(subs))
    return s % int(n_columns), s // int(n_columns)


def coord_to_subs(x, y, n_columns):
    return np.asarray(idl.iround(y)) * int(n_columns) + np.asarray(idl.iround(x))


def distance(x0, y0, x, y):
    """DISTANCE from (x0, y0) to each (x, y), with x0 and y0 made FLOAT."""
    x0 = F4(np.ravel(x0)[0])
    y0 = F4(np.ravel(y0)[0])
    x = np.asarray(x)
    y = np.asarray(y)
    dx = x - x0
    dy = y - y0
    out = np.sqrt(dx * dx + dy * dy)
    return out.astype(np.result_type(dx, dy, F4)) if out.ndim else out


def add_overlap(a1, a2, r1, r2):
    """ADD_OVERLAP: Array2 added into Array1 where they overlap, Array2's r2 on Array1's r1;
    in place."""
    lx1, ux1, ly1, uy1, lx2, ux2, ly2, uy2 = array_overlap(dims(a1), dims(a2), r1, r2)
    a1[ly1:uy1 + 1, lx1:ux1 + 1] = (a1[ly1:uy1 + 1, lx1:ux1 + 1]
                                    + a2[ly2:uy2 + 1, lx2:ux2 + 1]).astype(a1.dtype)


def extract_overlap(a1, a2, r1, r2):
    """EXTRACT_OVERLAP -> (over1, over2, lx1, ux1, ly1, uy1, lx2, ux2, ly2, uy2)."""
    b = array_overlap(dims(a1), dims(a2), r1, r2)
    lx1, ux1, ly1, uy1, lx2, ux2, ly2, uy2 = b
    return (a1[ly1:uy1 + 1, lx1:ux1 + 1], a2[ly2:uy2 + 1, lx2:ux2 + 1], *b)


def binary_array(a, threshold):
    return (np.asarray(a) >= threshold).astype(np.uint8)


def search2d(a, x, y, lo, hi):
    """SEARCH2D: the subscripts of the pixels lo <= value <= hi connected to (x, y) by
    their four neighbours."""
    a = np.asarray(a)
    ny, nx = a.shape
    inside = (a >= lo) & (a <= hi)
    seen = np.zeros_like(inside)
    if not inside[y, x]:
        raise ValueError("the starting pixel is out of range")
    stack = [(int(y), int(x))]
    seen[y, x] = True
    while stack:
        j, i = stack.pop()
        for dj, di in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            u, v = j + dj, i + di
            if 0 <= u < ny and 0 <= v < nx and inside[u, v] and not seen[u, v]:
                seen[u, v] = True
                stack.append((u, v))
    return np.flatnonzero(seen)


def image_core(a, threshold, x=None, y=None, subtract=False):
    """IMAGE_CORE: the part of Image connected to (x, y) and above Threshold, zero
    elsewhere -> (core, flag); flag says the threshold is above the starting pixel."""
    a = np.asarray(a)
    if x is None or y is None:
        x, y = get_max(a)
    if threshold > a[y, x]:
        return a, True
    w = search2d(a, x, y, threshold, a.max())
    flat = np.zeros(a.size, dtype=a.dtype)
    flat[w] = np.ravel(a)[w]
    if subtract:
        flat[w] = flat[w] - threshold
    return flat.reshape(a.shape), False


def peak_area(image, x=None, y=None, mag=1, cubic=False, abs_threshold=None,
              rel_threshold=None):
    """PEAK_AREA: the pixels of the peak at (x, y) above a threshold (half its height by
    default), the image magnified first by Mag; rounded when Mag is 1."""
    mag = max(idl.iround(mag), 1)
    if x is None or y is None:
        x, y = get_max(image)
    ima = np.asarray(image)
    sx, sy = dims(ima)
    if mag > 1:
        ima = (idl.congrid(ima, sx * mag, sy * mag, cubic=-0.5) if cubic
               else idl.rebin(ima, sx * mag, sy * mag))
    xm = idl.iround(x) * mag
    ym = idl.iround(y) * mag
    if abs_threshold is not None:
        threshold = abs_threshold
    else:
        rt = F4(0.5) if rel_threshold is None else rel_threshold
        threshold = rt * ima[ym, xm]
    binary = binary_array(ima, threshold).astype(F4)
    core, flag = image_core(binary, F4(0.5), x=xm, y=ym)
    if flag:
        return 0 if mag == 1 else F4(0)
    area = idl.total(core) / F4(F4(mag) ** 2)
    if mag == 1:
        return idl.iround(area)
    return F4(area)


def peak_width(image, **kw):
    """PEAK_WIDTH: the diameter of the circle as large as PEAK_AREA."""
    area = peak_area(image, **kw)
    return F4(np.sqrt(F4(4) * F4(area) / F4(math.pi)))


def fwhm(array, x=None, y=None, mag=1, cubic=False):
    """FWHM: the peak's width at half its height, the image magnified by Mag first
    (StarFinder's recommendation: MAG=3, /CUBIC)."""
    mag = max(idl.iround(mag), 1)
    a = np.asarray(array)
    sx, sy = dims(a)
    if mag > 1:
        a = (idl.congrid(a, sx * mag, sy * mag, cubic=-0.5) if cubic
             else idl.rebin(a, sx * mag, sy * mag))
    if x is None or y is None:
        xm, ym = get_max(a)
    else:
        xm, ym = idl.iround(x) * mag, idl.iround(y) * mag
    fw = peak_width(a, x=xm, y=ym)
    if mag > 1:
        fw = F4(F4(fw) / F4(mag))
    return fw


def centroid(a):
    """CENTROID: [xc, yc], the first moments."""
    a = np.asarray(a)
    sy, sx = a.shape
    tot = idl.total(a)
    xc = idl.total(a * idl.outer(idl.findgen(sx), np.ones(sy, dtype=np.int16))) / tot
    yc = idl.total(a * idl.outer(np.ones(sx, dtype=np.int16), idl.findgen(sy))) / tot
    return [xc, yc]


def plane(c, cx, cy, sx, sy=None):
    """PLANE: c + cx x + cy y on an sx x sy grid."""
    if sy is None:
        sy = sx
    x, y = _grid(int(sx), int(sy))
    p = c + cx * x
    return p + cy * y


@lru_cache(maxsize=64)
def _grid(sx, sy):
    """Each pixel's x and y; kept, so not to be written on."""
    x = idl.outer(idl.findgen(sx), np.ones(sy, dtype=F4))
    y = idl.outer(np.ones(sx, dtype=F4), idl.findgen(sy))
    x.flags.writeable = y.flags.writeable = False
    return x, y


def frequency(n):
    """FREQUENCY: FFT's frequencies in IDL's order, 0, 1, ..., -1."""
    n = int(n)
    f = np.zeros(n, dtype=F4)
    nv2 = n // 2
    f[:nv2 + 1] = idl.findgen(nv2 + 1)
    if n > 2:
        tail = nv2 - 1 if n % 2 == 0 else nv2
        f[nv2 + 1:] = -idl.reverse(idl.findgen(tail)) - F4(1)
    return f


def reciprocal_distance(x, y):
    """RECIPROCAL_DISTANCE: each point's distance to every other, an (n-1) x (n-1) array
    that only its minimum is asked of here."""
    x = np.asarray(x)
    y = np.asarray(y)
    n = x.size
    if n == 1:
        return np.zeros(1, dtype=F4)
    s = np.arange(n)
    d = np.zeros((n - 1, n - 1), dtype=F4)
    for i in range(n - 1):
        other = np.roll(np.roll(s, -i)[1:], i)
        d[i] = distance(x[i], y[i], x[other], y[other])
    return d


def relative_error(v1, v2):
    v1 = np.asarray(v1)
    v2 = np.asarray(v2)
    err = (v1 - v1).astype(np.result_type(v1, F4)) + 1
    w = v1 != 0
    err[w] = ((v2 - v1)[w] / v1[w])
    return err


def convergence(v1, v2, tolerance, absolute=False):
    err = (np.abs(np.asarray(v2) - np.asarray(v1)) if absolute
           else np.abs(relative_error(v1, v2)))
    return bool(np.max(err) < tolerance)


def array_partition(siz, n, overlap=False):
    """ARRAY_PARTITION: siz pixels in n parts of siz // n, the last taking what is left ->
    (lower, upper) bounds: the upper one the part's last pixel, or with OVERLAP the next
    part's first."""
    step = int(siz) // int(n)
    lo = np.arange(n, dtype=np.int64) * step
    up = lo + step if overlap else lo + step - 1
    up[-1] = siz if overlap else siz - 1
    return lo, up


def pick_region(lx, ux, ly, uy, x, y):
    """PICK_REGION: which of a grid of sub-regions holds (x, y), numbered x fastest: lx <= x
    < ux. The bounds must be array_partition's with OVERLAP: with the others a position in
    the last pixel of a region is in none, and the number returned is another region's."""
    lx, ux, ly, uy = (np.asarray(v) for v in (lx, ux, ly, uy))
    wx = np.flatnonzero((x >= lx) & (x < ux))
    wy = np.flatnonzero((y >= ly) & (y < uy))
    jx = int(wx[0]) if wx.size else -1
    jy = int(wy[0]) if wy.size else -1
    return jy * lx.size + jx


def extend_shift(a, xshift, yshift):
    """EXTEND_SHIFT: Array shifted by integers, what comes in made zero."""
    if xshift == 0 and yshift == 0:
        return a
    sx, sy = dims(a)
    xs, ys = idl.iround(xshift), idl.iround(yshift)
    big, _ = extend_array(a, sx + abs(xs), sy + abs(ys), no_off=True)
    return idl.shift(big, xs, ys)[:sy, :sx]


def replace_pix(data, x, y, boxsize=3, ngood_min=3, box_incr=2, maxit=5):
    """REPLACE_PIX: each bad pixel (x, y) replaced with the median of the good pixels in a
    box about it, the box widened until it holds NGOOD_MIN of them (or MAXIT tries)."""
    data = np.asarray(data)
    out = data.copy()
    x = np.atleast_1d(np.asarray(x, np.int64))
    y = np.atleast_1d(np.asarray(y, np.int64))
    for n in range(x.size):
        incr = 0
        it = 0
        while True:
            box, lx, ux, ly, uy = sub_array(data, boxsize + incr, reference=[x[n], y[n]])
            w = (x >= lx) & (x <= ux) & (y >= ly) & (y <= uy)
            nbad = int(w.sum())
            it += 1
            incr += box_incr
            if box.size - nbad >= ngood_min or it == maxit:
                break
        good = np.ones((uy - ly + 1, ux - lx + 1), bool)
        good[y[w] - ly, x[w] - lx] = False
        if good.any():
            out[y[n], x[n]] = idl.median(box[good], even=True)
    return out
