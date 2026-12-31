"""IDL's built-in routines as StarFinder uses them, with IDL's arithmetic.

StarFinder is IDL, and its numbers come from IDL's rules: an image read is float32 and stays
float32 through every operation that does not meet a double; a literal 1.5 is a float32; an
integer division truncates; ROUND goes half away from zero and gives a LONG; TOTAL of floats
adds them one after the other in float32. Each routine here does what its IDL namesake does,
checked against GDL (GNU's IDL) on the same arrays, so that a decision StarFinder takes on a
comparison -- a local maximum, a correlation over the threshold -- falls the same way.

Arrays are numpy's (ny, nx), which is IDL's [nx, ny] -- the same bytes. A routine that takes
IDL's x and y takes them in that order and indexes [y, x].
"""

from __future__ import annotations

import math

import numpy as np

from .. import jit

F4 = np.float32


def f4(value):
    """IDL's FLOAT()."""
    return np.asarray(value, dtype=F4) if np.ndim(value) else F4(value)


def iround(value):
    """IDL's ROUND: half away from zero, a LONG (an int64 here)."""
    if isinstance(value, (float, int, np.floating, np.integer)):
        v = float(value)
        if not math.isfinite(v):
            raise FloatingPointError("ROUND of a value that is not finite")
        k = math.floor(abs(v) + 0.5)
        return -k if v < 0 else k
    a = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        # IDL's ROUND of NaN is a nonsense integer that makes the next subscript fail; the
        # routines that CATCH errors (FITSTARS) take that failure as theirs.
        raise FloatingPointError("ROUND of a value that is not finite")
    r = np.sign(a) * np.floor(np.abs(a) + 0.5)
    return r.astype(np.int64) if r.ndim else int(r)


def idiv(a, b):
    """IDL's integer division: truncated toward zero."""
    if np.ndim(a) or np.ndim(b):
        a = np.asarray(a, dtype=np.int64)
        return np.where((a < 0) ^ (np.asarray(b) < 0), -(np.abs(a) // np.abs(b)),
                        np.abs(a) // np.abs(b))
    q = abs(int(a)) // abs(int(b))
    return -q if (a < 0) ^ (b < 0) else q


def imod(a, b):
    """IDL's MOD on integers: the remainder with the dividend's sign."""
    if np.ndim(a) or np.ndim(b):
        return np.fmod(np.asarray(a, dtype=np.int64), b)
    return int(math.fmod(int(a), int(b)))


def total(a):
    """TOTAL: float32 added one after the other in float32 (double in double)."""
    a = np.asarray(a)
    if a.size == 0:
        return a.dtype.type(0)
    if a.dtype == np.float32:
        return np.cumsum(a.ravel(), dtype=np.float32)[-1]
    if a.dtype.kind == "f":
        return np.cumsum(a.ravel(), dtype=np.float64)[-1]
    if a.dtype.kind == "c":
        return np.cumsum(a.ravel(), dtype=a.dtype)[-1]
    return F4(np.cumsum(a.ravel().astype(np.float32), dtype=np.float32)[-1])


def mean(a):
    """MEAN: TOTAL divided by the count, in the array's type (float32 for floats)."""
    a = np.asarray(a)
    if a.dtype == np.float64:
        return total(a) / np.float64(a.size)
    return F4(total(a.astype(np.float32, copy=False)) / F4(a.size))


def median(a, even: bool = False):
    """MEDIAN of all the values: an even count gives the upper of the two middle ones, or
    their mean with /EVEN."""
    v = np.sort(np.asarray(a).ravel())
    n = v.size
    if n == 0:
        raise ValueError("MEDIAN of nothing")
    if n % 2 or not even:
        return v[n // 2]
    lo, hi = v[n // 2 - 1], v[n // 2]
    if v.dtype.kind == "f":
        return (lo + hi) / v.dtype.type(2)
    return F4((F4(lo) + F4(hi)) / F4(2))


@jit.jit
def _median_filter(a, w):
    ny, nx = a.shape
    out = a.copy()
    n = (2 * w + 1) * (2 * w + 1)
    buf = np.empty(n, dtype=a.dtype)
    for i in range(w, ny - w):
        for j in range(w, nx - w):
            k = 0
            for u in range(i - w, i + w + 1):
                for v in range(j - w, j + w + 1):
                    buf[k] = a[u, v]
                    k += 1
            buf.sort()
            out[i, j] = buf[n // 2]
    return out


def median_width(a, width: int):
    """MEDIAN(Array, Width) on an image: the median of the width x width box, the pixels
    nearer the edge than width/2 left as they are. Width odd here, as StarFinder gives it."""
    a = np.ascontiguousarray(a)
    width = int(width)
    if width <= 1:
        return a.copy()
    return _median_filter(a, width // 2)


def shift(a, dx: int, dy: int = 0):
    """SHIFT: a circular shift, x then y."""
    a = np.asarray(a)
    if a.ndim == 1:
        return np.roll(a, int(dx))
    return np.roll(np.roll(a, int(dx), axis=1), int(dy), axis=0)


@jit.jit
def _convol_truncate(a, k, center_x, center_y):
    ny, nx = a.shape
    ky, kx = k.shape
    out = np.empty_like(a)
    for i in range(ny):
        for j in range(nx):
            s = a.dtype.type(0)
            for u in range(ky):
                y = i + u - center_y
                y = 0 if y < 0 else (ny - 1 if y > ny - 1 else y)
                for v in range(kx):
                    x = j + v - center_x
                    x = 0 if x < 0 else (nx - 1 if x > nx - 1 else x)
                    s += a[y, x] * k[u, v]
            out[i, j] = s
    return out


def convol_edge_truncate(a, kernel):
    """CONVOL(Array, Kernel, /EDGE_TRUNCATE): IDL's sum of Kernel[i] Array[t + i - c], the
    edge pixels repeated beyond the border; no scale. StarFinder's kernels are symmetric."""
    a = np.ascontiguousarray(a)
    k = np.ascontiguousarray(kernel, dtype=a.dtype)
    return _convol_truncate(a, k, k.shape[1] // 2, k.shape[0] // 2)


def _rebin_axis(a, n, axis):
    """GDL's Rebin1 along one axis: a block's values added one after the other and divided
    by the factor; or, expanding, first + (next - first) / factor * p, the last value's
    'next' itself."""
    a = np.moveaxis(np.asarray(a), axis, -1)
    m = a.shape[-1]
    t = a.dtype.type
    if n < m:
        f = m // n
        blocks = a[..., :n * f].reshape(a.shape[:-1] + (n, f))
        s = np.cumsum(blocks, axis=-1, dtype=a.dtype)[..., -1]
        out = (s / t(f)).astype(a.dtype)
    elif n > m:
        f = n // m
        first = a
        nxt = np.concatenate([a[..., 1:], a[..., -1:]], axis=-1)
        incr = ((nxt - first) / t(f)).astype(a.dtype)
        p = np.arange(f, dtype=a.dtype)
        out = (first[..., :, None] + incr[..., :, None] * p).astype(a.dtype)
        out = out.reshape(a.shape[:-1] + (m * f,))
    else:
        out = a
    return np.moveaxis(out, -1, axis)


def rebin(a, nx: int, ny: int):
    """REBIN to (nx, ny), integer factors, as GDL does it: the dimensions that shrink
    first, x before y, then those that grow, y before x."""
    a = np.asarray(a)
    nx, ny = int(nx), int(ny)
    if nx < a.shape[1]:
        a = _rebin_axis(a, nx, 1)
    if ny < a.shape[0]:
        a = _rebin_axis(a, ny, 0)
    if ny > a.shape[0]:
        a = _rebin_axis(a, ny, 0)
    if nx > a.shape[1]:
        a = _rebin_axis(a, nx, 1)
    return a


def congrid(a, nx: int, ny: int, cubic: float = -0.5):
    """CONGRID(Array, Nx, Ny, CUBIC=g): INTERPOLATE on the grid x = float(sx) / nx *
    FINDGEN(nx), the points past the last pixel taken at it (GDL's congrid.pro)."""
    a = np.asarray(a)
    sy, sx = a.shape
    x = F4(F4(sx) / F4(nx)) * findgen(nx)
    y = F4(F4(sy) / F4(ny)) * findgen(ny)
    return interpolate_grid(a, x, y, cubic=cubic)


def _cubic_weights(d, g):
    d2 = d * d
    d3 = d2 * d
    om = 1 - d
    om2 = om * om
    om3 = om2 * om
    op = 1 + d
    op2 = op * op
    op3 = op2 * op
    dm = 2 - d
    dm2 = dm * dm
    dm3 = dm2 * dm
    c1 = (g + 2) * d3 - (g + 3) * d2 + 1
    c2 = (g + 2) * om3 - (g + 3) * om2 + 1
    c0 = g * op3 - 5 * g * op2 + 8 * g * op - 4 * g
    c3 = g * dm3 - 5 * g * dm2 + 8 * g * dm - 4 * g
    return c0, c1, c2, c3


#: Without numba the kernel's loops would crawl: numpy does the same sums, whole arrays.
COMPILED = jit.available()
_weights = jit.jit(_cubic_weights)


@jit.jit
def _cubic_axis(at, n, g):
    """For each position along an axis of n pixels: its four neighbours and their weights."""
    index = np.empty((4, at.size), np.int64)
    weight = np.empty((4, at.size))
    for i in range(at.size):
        k = int(np.floor(min(max(at[i], 0.0), float(n - 1))))
        for d in range(4):
            index[d, i] = min(max(k + d - 1, 0), n - 1)
        w0, w1, w2, w3 = _weights(at[i] - index[1, i], g)
        weight[0, i], weight[1, i], weight[2, i], weight[3, i] = w0, w1, w2, w3
    return index, weight


@jit.jit
def _cubic_kernel(data, xs, ys, g):
    """The cubic convolution along x of each row, then along y. The four terms are added in
    interpolate_grid's order: the last bit depends on it."""
    ny, nx = data.shape
    xi, cx = _cubic_axis(xs, nx, g)
    yi, cy = _cubic_axis(ys, ny, g)
    along = np.empty((ny, xs.size))
    for j in range(ny):
        for i in range(xs.size):
            along[j, i] = (cx[1, i] * data[j, xi[1, i]] + cx[2, i] * data[j, xi[2, i]]
                           + cx[0, i] * data[j, xi[0, i]] + cx[3, i] * data[j, xi[3, i]])
    out = np.empty((ys.size, xs.size))
    for j in range(ys.size):
        j0, j1, j2, j3 = yi[0, j], yi[1, j], yi[2, j], yi[3, j]
        c0, c1, c2, c3 = cy[0, j], cy[1, j], cy[2, j], cy[3, j]
        for i in range(xs.size):
            out[j, i] = (c1 * along[j1, i] + c2 * along[j2, i] + c0 * along[j0, i]
                         + c3 * along[j3, i])
    return out


def _cubic(data, xs, ys, g):
    if COMPILED and np.isfinite(xs).all() and np.isfinite(ys).all():
        return _cubic_kernel(data, xs, ys, g)
    ny, nx = data.shape
    ix = np.floor(np.clip(xs, 0, nx - 1)).astype(np.int64)
    iy = np.floor(np.clip(ys, 0, ny - 1)).astype(np.int64)
    xi = [np.clip(ix + d, 0, nx - 1) for d in (-1, 0, 1, 2)]
    yi = [np.clip(iy + d, 0, ny - 1) for d in (-1, 0, 1, 2)]
    cx = _cubic_weights(xs - xi[1], g)
    cy = _cubic_weights(ys - yi[1], g)
    along = (cx[1] * data[:, xi[1]] + cx[2] * data[:, xi[2]] + cx[0] * data[:, xi[0]]
             + cx[3] * data[:, xi[3]])
    return (cy[1][:, None] * along[yi[1]] + cy[2][:, None] * along[yi[2]]
            + cy[0][:, None] * along[yi[0]] + cy[3][:, None] * along[yi[3]])


def interpolate_grid(a, x, y, cubic: float | None = None, missing=None):
    """INTERPOLATE(Array, X, Y, /GRID[, CUBIC=g][, MISSING=m]): bilinear, or cubic
    convolution with parameter g, worked in double as IDL documents it, the neighbours
    beyond the edge taken at the edge, points outside [0, n-1] given Missing (or the
    nearest edge's value when Missing is not set)."""
    a = np.asarray(a)
    ny, nx = a.shape
    xs = np.asarray(x).astype(np.float64)
    ys = np.asarray(y).astype(np.float64)
    if missing is None:
        xs = np.clip(xs, 0, nx - 1)
        ys = np.clip(ys, 0, ny - 1)
    data = a.astype(np.float64)
    if cubic is not None:
        out = _cubic(data, xs, ys, float(cubic))
    else:
        cx = np.clip(xs, 0, nx - 1)
        cy = np.clip(ys, 0, ny - 1)
        ix = np.minimum(np.floor(cx).astype(np.int64), max(nx - 2, 0))
        iy = np.minimum(np.floor(cy).astype(np.int64), max(ny - 2, 0))
        dx = cx - ix
        dy = cy - iy
        jx = np.minimum(ix + 1, nx - 1)
        jy = np.minimum(iy + 1, ny - 1)
        top = data[iy][:, ix] * (1 - dx) + data[iy][:, jx] * dx
        bot = data[jy][:, ix] * (1 - dx) + data[jy][:, jx] * dx
        out = top * (1 - dy)[:, None] + bot * dy[:, None]
    if missing is not None:
        out[:, (xs < 0) | (xs > nx - 1)] = missing
        out[(ys < 0) | (ys > ny - 1), :] = missing
    return np.ascontiguousarray(out.astype(a.dtype if a.dtype.kind == "f" else np.float32))


def findgen(n):
    return np.arange(int(n), dtype=F4)


def reverse(a):
    return np.asarray(a)[::-1]


def sort(a):
    """SORT's subscripts: ascending, equal values in their order (GDL's merge sort)."""
    return np.argsort(np.asarray(a), kind="stable")


def where(mask):
    """WHERE's subscripts in IDL's (x fastest) order, as a flat index."""
    return np.flatnonzero(np.asarray(mask))


def max_with_index(a):
    """MAX(Array, Index): the first of the largest."""
    a = np.asarray(a)
    k = int(np.argmax(a))
    return a.ravel()[k], k


def min_with_index(a):
    a = np.asarray(a)
    k = int(np.argmin(a))
    return a.ravel()[k], k


def outer(a, b):
    """IDL's a # b for vectors: (a # b)[i, j] = a[i] b[j], i along x -- numpy's [j, i]."""
    return np.multiply.outer(np.asarray(b), np.asarray(a))
