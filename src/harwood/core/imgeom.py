"""IRAF's images.imgeom: blocks averaged or repeated, images magnified, lines shifted.

From images/imgeom/src (blkav.gx, blkrp.gx, t_magnify.x, shiftlines.x) and math/iminterp
(ii_eval.x, asifit.x) of iraf-community 2.18, in the type IRAF works in and in its order,
so that the pixels are its own. numpy's axes: axis 1 is the last.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import numpy as np

from . import imshift
from . import msi as M

f32 = np.float32

NYOUT2 = 16
NMARGIN = 3
NMARGIN_SPLINE3 = 16
DX = f32(0.001)


# -------------------------------------------------------------------- blocks


def _starts(shape, factors) -> list[np.ndarray]:
    return [np.arange(0, n, b) for n, b in zip(shape, factors, strict=True)]


def blocks(data: np.ndarray, factors, how=np.add) -> np.ndarray:
    """`how` over each block, exactly for integers; factors go with data's own axes."""
    out = data
    for axis, at in enumerate(_starts(data.shape, factors)):
        out = how.reduceat(out, at, axis=axis)
    return out


def counts(shape, factors) -> np.ndarray:
    """How many pixels each block has: those at the end may be cut short."""
    out = np.ones(())
    for n, b in zip(shape, factors, strict=True):
        out = np.multiply.outer(out, np.minimum(b, n - np.arange(0, n, b)))
    return out


def blkavg(data: np.ndarray, factors, option: str = "average") -> np.ndarray:
    """blkavr, blkavd and blkavl: the lines of a block added up, then along the line.

    With integers IRAF's average is cut to a whole number, so positive counts come out half
    a count low on the average; and the sum along the line is made in single precision."""
    data = np.asarray(data)
    whole = data.dtype.kind in "iu"
    work = np.int64 if whole else data.dtype.type
    real = f32 if whole else work
    *outer, bx = factors
    out = data.astype(work)
    # The lines, in the order they are stored: the first axis is the slowest.
    lines = np.moveaxis(out, -1, 0).reshape(data.shape[-1], -1)
    where = np.arange(lines.shape[1]).reshape(data.shape[:-1])
    shape = tuple(-(-n // b) for n, b in zip(data.shape[:-1], outer, strict=True))
    accum = np.zeros((data.shape[-1], int(np.prod(shape, dtype=int))), dtype=work)
    many = np.zeros(accum.shape[1], dtype=np.int64)
    index = np.zeros(data.shape[:-1], dtype=np.int64)
    for axis, b in enumerate(outer):
        at = np.arange(data.shape[axis]) // b
        index = index * shape[axis] + at.reshape([-1 if k == axis else 1
                                                  for k in range(len(outer))])
    index, where = index.ravel(), where.ravel()
    # One line of each block at a time, which adds them in IRAF's order.
    nth = np.zeros(index.size, dtype=np.int64)
    order = np.argsort(index, kind="stable")
    sizes = np.bincount(index, minlength=many.size)
    nth[order] = np.concatenate([np.arange(n) for n in sizes]) if sizes.size else nth
    for k in range(int(sizes.max())):
        now = nth == k
        accum[:, index[now]] += lines[:, where[now]]
    many[:] = sizes

    nx = data.shape[-1]
    result = np.zeros((-(-nx // bx), accum.shape[1]), dtype=work)
    full = nx // bx
    average = option == "average"
    for block in range(result.shape[0]):
        rows = accum[block * bx:(block + 1) * bx]
        if block < full and bx <= 1:
            result[block] = rows[0]
            continue
        total = np.zeros(accum.shape[1], dtype=real)
        for row in rows:
            total = total + row.astype(real)
        if average:
            total = total / real(len(rows))
        result[block] = np.trunc(total) if whole else total
    if average:
        if whole:
            result = np.trunc(result / many).astype(np.int64)
        else:
            result = result / many.astype(work)
    return np.moveaxis(result.reshape(-1, *shape), 0, -1)


def blkrep(data: np.ndarray, factors) -> np.ndarray:
    """blkrp: each pixel a block."""
    out = np.asarray(data)
    for axis, b in enumerate(factors):
        out = np.repeat(out, b, axis=axis)
    return out


def rescale(source, header, scale, shift) -> None:
    """mw_scale and mw_shift of the pixels, and mw_saveim into header: pixel p of the input
    is pixel scale * p + shift of the output. `source` is the input's header."""
    from . import imwcs
    from .wcsctran import translated

    if "NAXIS" not in source:           # a header without its structural cards, as mef's
        source = source.copy()
        source.insert(0, ("NAXIS", len(shift)))
    mw = imwcs.loadim(source)
    n = min(len(shift), mw.ndim)
    zero = [0.0] * n
    if scale is not None:
        translated(mw, zero, [[float(scale[i]) if i == j else 0.0 for j in range(n)]
                              for i in range(n)], zero, n)
    translated(mw, zero, [[float(i == j) for j in range(n)] for i in range(n)],
               [float(v) for v in shift[:n]], n)
    imwcs.saveim(mw, header)


# -------------------------------------------------------- a line's interpolant


class Asi:
    """asisinit, asifit and asivector, on many lines at once: lines[k] is one."""

    def __init__(self, text: str, shift=None):
        """`shift`: shiftlines' own sinc, a table for that one offset."""
        self.kind, width, self.nincr, self.extra = M.msitype(text)
        if not self.kind:
            raise ValueError(f"'{text}' is not an interpolant")
        self.nsinc = (width - 1) // 2
        self.table = None
        if self.kind in ("sinc", "lsinc") and shift is not None:
            self.kind = "lsinc"
            self.table = M.sinctable(2 * self.nsinc + 1, 1, shift)
        elif self.kind == "lsinc":
            n = self.nincr + 1 if self.nincr > 1 else self.nincr
            self.table = M.sinctable(2 * self.nsinc + 1, n,
                                     None if self.nincr > 1 else self.extra)

    def __call__(self, lines: np.ndarray, x: np.ndarray) -> np.ndarray:
        data = np.atleast_2d(np.asarray(lines, dtype=f32))
        return getattr(self, f"_{self.kind}")(data, np.asarray(x, dtype=f32))

    @staticmethod
    def _nearest(data, x):
        return data[:, (x + f32(0.5)).astype(np.int64) - 1]

    @staticmethod
    def _split(x):
        nx = x.astype(np.int64)
        return nx, (x - nx.astype(f32)).astype(f32)

    def _linear(self, data, x):
        c = np.concatenate([data, f32(2) * data[:, -1:] - data[:, -2:-1]], axis=1)
        nx, d = self._split(x)
        return d * c[:, nx] + ((nx + 1).astype(f32) - x) * c[:, nx - 1]

    def _poly3(self, data, x):
        c = imshift._project_lines(data, 1, 2)
        nx, d = self._split(x)
        e = f32(1) - d
        m1, z, p1, p2 = (c[:, nx + k] for k in (-1, 0, 1, 2))
        sixth = f32(f32(1) / f32(6))
        cd20 = sixth * (p1 - f32(2) * z + m1)
        cd21 = sixth * (p2 - f32(2) * p1 + z)
        return (d * (p1 + (d * d - f32(1)) * cd21) + e * (z + (e * e - f32(1)) * cd20))

    def _poly5(self, data, x):
        c = imshift._project_lines(data, 2, 3)
        nx, d = self._split(x)
        e = f32(1) - d
        m2, m1, z, p1, p2, p3 = (c[:, nx + 1 + k] for k in (-2, -1, 0, 1, 2, 3))
        sixth, tenth = f32(f32(1) / f32(6)), f32(f32(1) / f32(120))
        two, four, six = f32(2), f32(4), f32(6)
        cd20 = sixth * (p1 - two * z + m1)
        cd21 = sixth * (p2 - two * p1 + z)
        cd40 = tenth * (m2 - four * m1 + six * z - four * p1 + p2)
        cd41 = tenth * (m1 - four * z + six * p1 - four * p2 + p3)
        return (d * (p1 + (d * d - f32(1)) * (cd21 + (d * d - four) * cd41))
                + e * (z + (e * e - f32(1)) * (cd20 + (e * e - four) * cd40)))

    def _spline3(self, data, x):
        n = data.shape[1]
        c = np.zeros((data.shape[0], n + 3), dtype=f32)
        c[:, 1:n + 1] = data
        c = imshift._spline2d(c, n)
        nx, d = self._split(x)
        m1, z, p1, p2 = (c[:, nx + k] for k in (-1, 0, 1, 2))
        three, four = f32(3), f32(4)
        c0 = m1 + four * z + p1
        c1 = three * (p1 - m1)
        c2 = three * (m1 - f32(2) * z + p1)
        c3 = -m1 + three * z - three * p1 + p2
        return c0 + d * (c1 + d * (c2 + d * c3))

    def _near(self, data, x, value):
        """What ii_sinc and ii_lsinc do apart: off the line, and on a pixel."""
        n = data.shape[1]
        xc = imshift._nint_r(x)
        d = (x - xc.astype(f32)).astype(f32)
        on = np.abs(d) < DX
        value[:, on] = data[:, np.clip(xc[on], 1, n) - 1]
        value[:, (xc < 1) | (xc > n)] = 0
        return value

    def _sinc(self, data, x):
        from .asi import _sinc_taper

        n = data.shape[1]
        taper = _sinc_taper(self.nsinc)
        xc = imshift._nint_r(x)
        d = (x - xc.astype(f32)).astype(f32)
        dxn = (d + xc.astype(f32)).astype(f32)
        total = np.zeros((data.shape[0], x.size), dtype=f32)
        weight = np.zeros(x.size, dtype=f32)
        for k in range(-self.nsinc, self.nsinc + 1):
            with np.errstate(divide="ignore", invalid="ignore"):
                w = (taper[k + self.nsinc] / (dxn - (xc + k).astype(f32))).astype(f32)
                total = total + w * data[:, np.clip(xc + k, 1, n) - 1]
            weight = weight + w
        with np.errstate(divide="ignore", invalid="ignore"):
            return self._near(data, x, total / weight)

    def _lsinc(self, data, x):
        n, rows = data.shape[1], self.table.shape[0]
        xc = imshift._nint_r(x)
        d = (x - xc.astype(f32)).astype(f32)
        lut = (np.zeros(x.size, dtype=np.int64) if rows == 1
               else imshift._nint_r((f32(0.5) - d) * f32(rows - 1)))
        total = np.zeros((data.shape[0], x.size), dtype=f32)
        for k in range(-self.nsinc, self.nsinc + 1):
            total = total + (self.table[lut, k + self.nsinc]
                             * data[:, np.clip(xc + k, 1, n) - 1])
        return self._near(data, x, total)

    def _drizzle(self, data, x):
        c = np.concatenate([data, f32(2) * data[:, -1:] - data[:, -2:-1]], axis=1)
        return imshift._driz_rows(x, c, max(imshift.MIN_PIXFRAC, min(self.extra, 1.0)))


# ------------------------------------------------------------------- magnify


def step(mag) -> f32:
    """The input pixels one output pixel covers: a negative magnification is that number."""
    mag = f32(mag)
    return f32(-mag) if mag < 0 else f32(f32(1) / mag) if mag > 0 else f32(0)


def _margin(kind: str, nsinc: int, *steps) -> int:
    if kind == "spline3":
        return NMARGIN_SPLINE3
    if kind in ("sinc", "lsinc"):
        return nsinc
    if kind == "drizzle":
        return max(*(int(imshift._nint_r(d)) for d in steps), NMARGIN)
    return NMARGIN


def _limits(lo, hi, n: int, d: f32) -> tuple[f32, f32, int]:
    lo = f32(1.0) if lo is None else f32(lo)
    hi = f32(n) if hi is None else f32(hi)
    if lo > hi:
        raise ValueError("the window ends before it begins")
    return lo, hi, int(f32(f32(f32(hi - lo) / d) + f32(1)))


def _positions(lo: f32, d: f32, first: int, last: int, origin: int, drizzle: bool):
    """Where output pixels first..last fall in a buffer whose first pixel is `origin`:
    their centres or, for drizzle, their two edges."""
    i = np.arange(first, last + 1, dtype=f32)

    def at(steps):
        return ((lo + steps * d).astype(f32) - f32(origin)).astype(f32) + f32(1)

    if drizzle:
        return np.ravel(np.column_stack((at(i - f32(1.5)), at(i - f32(0.5))))).astype(f32)
    return at(i - f32(1)).astype(f32)


def _window(lo: f32, hi: f32, margin: int) -> tuple[int, int]:
    first = int(lo) - margin
    return (first - 1 if first <= 0 else first), int(imshift._nint_r(hi)) + margin + 1


def magnify_line(data, dx, x1=None, x2=None, interp="linear", boundary="nearest",
                 constant=0.0, flux=True):
    """mg_magnify1. Returns the line and the x1 used."""
    data = np.asarray(data, dtype=f32)
    dx = f32(dx)
    x1, x2, nx = _limits(x1, x2, data.size, dx)
    asi = Asi(interp)
    margin = _margin(asi.kind, asi.nsinc, dx)
    col1, col2 = _window(x1, x2, margin)
    pad = max(1 - col1, col2 - data.size, 0)
    line = _edges(data[None], (0, 0), (pad, pad), boundary, constant)
    x = _positions(x1, dx, 1, nx, col1, asi.kind == "drizzle")
    out = asi(line[:, col1 - 1 + pad:col2 + pad], x)[0].astype(f32)
    return (out * dx if flux else out), x1


def _edges(data, ypad, xpad, boundary, constant):
    """IMIO's boundary extension."""
    for axis, (before, after) in ((0, ypad), (1, xpad)):
        n = data.shape[axis]
        at = np.arange(-before, n + after)
        if boundary == "constant":
            shape = [(0, 0), (0, 0)]
            shape[axis] = (before, after)
            data = np.pad(data, shape, constant_values=f32(constant))
            continue
        if boundary == "wrap":
            at = at % n
        elif boundary == "reflect":
            around = max(2 * (n - 1), 1)
            at = at % around
            at = np.where(at >= n, around - at, at)
        else:
            at = np.clip(at, 0, n - 1)
        data = np.take(data, at, axis=axis)
    return data


def magnify(data, dx, dy, x1=None, x2=None, y1=None, y2=None, interp="linear",
            boundary="nearest", constant=0.0, flux=True):
    """mg_magnify2. Returns the image and the x1, y1 used."""
    data = np.asarray(data, dtype=f32)
    dx, dy = f32(dx), f32(dy)
    nlines, ncols = data.shape
    x1, x2, nx = _limits(x1, x2, ncols, dx)
    y1, y2, ny = _limits(y1, y2, nlines, dy)
    kind, width, nincr, shift = M.msitype(interp)
    if not kind:
        raise ValueError(f"'{interp}' is not an interpolant")
    extras = M.msisinit(kind, width, nincr, shift)
    nsinc = extras.get("nsinc", 0)
    margin = _margin(kind, nsinc, dx, dy)
    col1, col2 = _window(x1, x2, margin)
    drizzle = kind == "drizzle"
    x = _positions(x1, dx, 1, nx, col1, drizzle)

    def lines(l1, l2):
        def at(k):
            return f32(y1 + f32(f32(k - 1) * dy))

        first = int(f32(at(l1) - f32(margin)))
        last = int(f32(f32(at(l2) + f32(margin)) + f32(1)))
        return (first - 1 if first <= 0 else first), last

    top = lines(max(1, ny - NYOUT2), ny)[1]
    xpad = max(1 - col1, col2 - ncols, 0)
    ypad = max(1 - lines(1, 1)[0], top - nlines, 0)
    wide = _edges(data, (ypad, ypad), (xpad, xpad), boundary, constant)
    out = np.empty((ny, nx), dtype=f32)
    first = last = 0
    buf = fit = None
    for l1 in range(1, ny + 1, NYOUT2):
        l2 = min(l1 + NYOUT2 - 1, ny)
        need = lines(l1, l2)
        if buf is None or need[0] < first or need[1] > last:
            first, last = need
            buf = wide[first - 1 + ypad:last + ypad, col1 - 1 + xpad:col2 + xpad]
            fit = None
        y = _positions(y1, dy, l1, l2, first, drizzle)
        if kind == "nearest":
            got = buf[np.ix_((y + f32(0.5)).astype(np.int64) - 1,
                             (x + f32(0.5)).astype(np.int64) - 1)]
        elif kind == "sinc":
            got = imshift._grsinc(buf, x, y, nsinc)
        elif kind == "lsinc":
            if fit is None:
                fit = M.msifit(kind, buf)
                fit.nsinc, fit.table = nsinc, extras["table"]
            got = M.msivector(fit, np.tile(x, y.size),
                              np.repeat(y, x.size)).reshape(y.size, x.size)
        elif drizzle:
            got = imshift._drizzle(buf, x, y, extras["xfrac"], extras["yfrac"])
        else:
            got = imshift._grid(buf, x, y, kind)
        out[l1 - 1:l2] = got
    return (out * f32(dx * dy) if flux else out), x1, y1


# ---------------------------------------------------------------- shiftlines


def whole(shift) -> bool:
    """fp_equalr of the shift and its whole part."""
    shift = f32(shift)
    part = f32(int(shift))
    return bool(shift == part or abs(shift - part) <= 2 * np.finfo(f32).eps * abs(shift))


def shiftlines(data, shift, interp="linear", boundary="nearest", constant=0.0):
    """sh_linesi and sh_lines: every line moved by `shift` pixels, positive to the right.
    A whole shift moves the pixels as they are, in the type they have."""
    data = np.asarray(data)
    n = data.shape[-1]
    shift = f32(shift)
    if abs(shift) > n:
        raise ValueError("the shift is longer than the lines")
    lines = data.reshape(-1, n)
    if whole(shift):
        k = int(shift)
        pad = abs(k)
        wide = _line_edges(lines, pad, boundary, constant)
        return wide[:, pad - k:pad - k + n].reshape(data.shape)
    dx = f32(abs(f32(shift - f32(int(shift)))))
    delta = f32(f32(1) - dx) if shift > 0 else dx
    asi = Asi(interp, f32(delta - f32(imshift._nint_r(delta))))
    margin = asi.nsinc if asi.kind == "lsinc" else NMARGIN
    at = f32(delta + f32(margin))
    i = np.arange(1, n + 1, dtype=f32)
    if asi.kind == "drizzle":
        x = np.ravel(np.column_stack(((i + at) - f32(0.5), (i + at) + f32(0.5))))
    else:
        x = i + at
    cx = f32(f32(f32(1) - f32(margin)) - shift)
    first = int(cx) - 1 if cx <= 0 else int(cx)
    last = int(f32(f32(f32(f32(n) - shift) + f32(margin)) + f32(1)))
    pad = max(1 - first, last - n, 0)
    wide = _line_edges(lines.astype(f32), pad, boundary, constant)
    return asi(wide[:, first - 1 + pad:last + pad],
               x).astype(f32).reshape(data.shape)


def _line_edges(lines, pad, boundary, constant):
    if boundary == "constant":
        value = np.asarray(constant).astype(lines.dtype)
        return np.pad(lines, ((0, 0), (pad, pad)), constant_values=value)
    return _edges(lines, (0, 0), (pad, pad), boundary, constant)
