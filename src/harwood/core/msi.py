"""IRAF's 2-D image interpolator, math/iminterp's msi: msifit and msivector for the
types illumination offers -- nearest, linear, poly3, poly5 and spline3.

The coefficient array is IRAF's: one flat vector, 1-based, the data placed at
MSI_FSTPNT with room around them, and extended by boundary projection (a row's
extra points 2 a[edge] - a[edge -+ k], then the columns the same way), or for
spline3 the B-spline coefficients with natural end conditions. Everything is
single precision, as IRAF computes it, and the evaluators are ii_bieval.x's
loops: the central differences of poly3 and poly5, cached while the point stays
in the same pixel, and the cubic B-splines of spline3.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .jit import jit

f32 = np.float32
TYPES = ("nearest", "linear", "poly3", "poly5", "spline3", "sinc", "lsinc", "drizzle")
_MIN = {"nearest": 1, "linear": 2, "poly3": 4, "poly5": 6, "spline3": 4, "sinc": 1,
        "lsinc": 1, "drizzle": 2}
_PAD = {"nearest": 0, "linear": 1, "poly3": 3, "poly5": 5, "spline3": 3, "sinc": 0,
        "lsinc": 0, "drizzle": 1}
NSINC = 15                  #: half width of the default sinc
NINCR = 20                  #: lsinc's look-up resolution
HALFPI = np.float32(1.5707963267948966192)


class MsiError(ValueError):
    """What msifit stops on, in its words."""


@dataclass
class Msi:
    kind: str
    nxcoeff: int
    nycoeff: int
    fstpnt: int
    coeff: np.ndarray            #: 1-based: coeff[0] is unused
    nsinc: int = 0               #: msisinit's half width
    table: np.ndarray | None = None      #: lsinc's, [luty, lutx, j, k]
    xfrac: float = 1.0           #: drizzle's pixel fractions
    yfrac: float = 1.0
    badval: float = 0.0


def msitype(text: str) -> tuple[str, int, int, float | None]:
    """msitype: an interpolant's name -- or an abbreviation strdic accepts --
    sinc21 or lsinc21 for a width, lsinc21[0.3] for a fixed shift and
    lsinc21[10] for the look-up resolution, drizzle[0.5] for a pixel fraction.
    Returns (kind, full width, increments, shift or pixfrac); kind is "" when it
    is none of them."""
    import re

    text = str(text).strip()
    hits = [t for t in TYPES if t.startswith(text)] if text else []
    if text in TYPES:
        hits = [text]
    if len(hits) == 1:
        kind = hits[0]
        if kind == "lsinc":
            return kind, 2 * NSINC + 1, NINCR, None
        if kind == "sinc":
            return kind, 2 * NSINC + 1, 0, None
        if kind == "drizzle":
            return kind, 0, 0, 1.0
        return kind, 0, 0, None
    if text.startswith("lsinc"):
        m = re.match(r"([+-]?\d+)", text[5:])
        if not m:
            return "lsinc", 2 * NSINC + 1, NINCR, None
        nsinc = int(m.group(1))
        rest = text[5 + m.end():]
        if rest.startswith("["):
            rest = rest[1:]
        m2 = re.match(r"[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?", rest)
        if not m2 or rest[m2.end():m2.end() + 1] != "]":
            return "lsinc", nsinc, NINCR, None
        shift = float(np.float32(float(m2.group(0).replace("d", "e").replace("D", "e"))))
        if -0.5 <= shift < 0.5:
            return "lsinc", nsinc, 1, shift
        return "lsinc", nsinc, _nint_py(shift), None
    if text.startswith("sinc"):
        m = re.match(r"([+-]?\d+)", text[4:])
        return "sinc", int(m.group(1)) if m else 2 * NSINC + 1, 0, None
    if text.startswith("drizzle"):
        rest = text[7:]
        if rest.startswith("["):
            rest = rest[1:]
        m2 = re.match(r"[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?", rest)
        if not m2 or rest[m2.end():m2.end() + 1] != "]":
            return "drizzle", 0, 0, 1.0
        frac = float(np.float32(float(m2.group(0))))
        return "drizzle", 0, 0, 1.0 if frac < 0.0 or frac > 1.0 else frac
    return "", 0, 0, None


def _nint_py(v: float) -> int:
    import math

    return int(math.floor(v + 0.5)) if v >= 0 else -int(math.floor(0.5 - v))


def sinctable(nconv: int, nincr: int, shift: float | None) -> np.ndarray:
    """ii_sinctable: [nincr, nconv], each row a tapered sinc normalised to one;
    one row at a fixed shift, or nincr rows from -0.5 to 0.5."""
    f = np.float32
    nsinc = (nconv - 1) // 2
    sconst = f(f(HALFPI / f(nsinc)) * f(HALFPI / f(nsinc)))
    a2, a4 = f(-0.49670), f(0.03705)
    fsign = f(1.0) if nsinc % 2 == 0 else f(-1.0)
    out = np.zeros((nincr, nconv), dtype=f)

    def row(dx, x, fixed):
        xsign = fsign
        total = f(0.0)
        r = np.zeros(nconv, dtype=f)
        lim = None if fixed else f(f(0.5) / f(nincr - 1))
        for j in range(1, nconv + 1):
            if fixed:
                one = x == 0.0
                zero = dx == 0.0
            else:
                one = (x >= -lim) and (x < lim)
                zero = (dx >= -lim) and (dx < lim)
            if one:
                v = f(1.0)
            elif zero:
                v = f(0.0)
            else:
                dx2 = f(sconst * f((j - nsinc - 1) ** 2))
                taper = f(f(f(1.0) + f(a2 * dx2)) + f(f(a4 * dx2) * dx2))
                v = f(f(xsign / x) * f(taper * taper))
            r[j - 1] = v
            total = f(total + v)
            x = f(x + f(1.0))
            xsign = f(-xsign)
        return (r / total).astype(f)

    if shift is not None:
        dx = f(shift)
        out[0] = row(dx, f(f(-nsinc) - dx), True)
    else:
        for i in range(1, nincr + 1):
            dx = f(f(-0.5) + f(f(i - 1) / f(nincr - 1)))
            out[i - 1] = row(dx, f(f(-nsinc) + dx), False)
    return out


def msisinit(kind: str, width: int, nincr: int, shift: float | None) -> dict:
    """msisinit's extras: the half width, lsinc's table, drizzle's fractions."""
    if kind == "lsinc":
        nsinc = (width - 1) // 2
        n = nincr + 1 if nincr > 1 else nincr
        sh = None if nincr > 1 else shift
        nconv = 2 * nsinc + 1
        fx = sinctable(nconv, n, sh)
        table = (fx[None, :, None, :] * fx[:, None, :, None]).astype(np.float32)
        return {"nsinc": nsinc, "table": table}
    if kind == "sinc":
        return {"nsinc": (width - 1) // 2}
    if kind == "drizzle":
        frac = float(max(np.float32(0.001), min(np.float32(shift), np.float32(1.0))))
        return {"xfrac": frac, "yfrac": frac}
    return {}


def msifit(kind: str, data: np.ndarray) -> Msi:
    """msifit of data[ny, nx] (IRAF's datain[nx, ny])."""
    data = np.asarray(data, dtype=f32)
    nypix, nxpix = data.shape
    if nxpix < _MIN[kind] or nypix < _MIN[kind]:
        raise MsiError("MSIFIT: Too few data points.")
    pad = _PAD[kind]
    nxc, nyc = nxpix + pad, nypix + pad
    fstpnt = {"nearest": 0, "linear": 0, "poly3": nxc + 1, "poly5": 2 * nxc + 2,
              "spline3": nxc + 1, "sinc": 0, "lsinc": 0, "drizzle": 0}[kind]
    c = np.zeros(nxc * nyc + 1, dtype=f32)
    fptr = fstpnt                    # COEFF(fptr + 1) is the first data point
    rptr = fptr
    for j in range(nypix):
        c[rptr + 1:rptr + 1 + nxpix] = data[j]
        rptr += nxc

    def row(first: int) -> slice:
        return slice(first, first + nxc)

    def awsur(a: int, b: int, out: int) -> None:
        """c = a * 2 + b * -1, a row at a time: rows given by their first element."""
        c[row(out)] = (c[row(a)] * f32(2.0) + c[row(b)] * f32(-1.0)).astype(f32)

    two = f32(2.0)
    if kind in ("linear", "drizzle"):
        rptr = fptr + nxpix
        for _ in range(nypix):
            c[rptr + 1] = f32(two * c[rptr] - c[rptr - 1])
            rptr += nxc
        last = 1 + (nyc - 1) * nxc
        awsur(last - nxc, last - 2 * nxc, last)
    elif kind == "poly3":
        rptr, nptr = fptr, fptr + nxpix
        for _ in range(nypix):
            c[rptr] = f32(two * c[rptr + 1] - c[rptr + 2])
            c[nptr + 1] = f32(two * c[nptr] - c[nptr - 1])
            c[nptr + 2] = f32(two * c[nptr] - c[nptr - 2])
            rptr += nxc
            nptr += nxc
        first = [1 + i * nxc for i in range(3)]
        awsur(first[1], first[2], first[0])
        last = [1 + (nyc - 1) * nxc - i * nxc for i in range(5)]
        awsur(last[2], last[3], last[1])
        awsur(last[2], last[4], last[0])
    elif kind == "poly5":
        rptr, nptr = fptr, fptr + nxpix
        for _ in range(nypix):
            c[rptr - 1] = f32(two * c[rptr + 1] - c[rptr + 3])
            c[rptr] = f32(two * c[rptr + 1] - c[rptr + 2])
            c[nptr + 1] = f32(two * c[nptr] - c[nptr - 1])
            c[nptr + 2] = f32(two * c[nptr] - c[nptr - 2])
            c[nptr + 3] = f32(two * c[nptr] - c[nptr - 3])
            rptr += nxc
            nptr += nxc
        first = [1 + i * nxc for i in range(5)]
        awsur(first[2], first[4], first[0])
        awsur(first[2], first[3], first[1])
        last = [1 + (nyc - 1) * nxc - i * nxc for i in range(7)]
        awsur(last[3], last[6], last[0])
        awsur(last[3], last[5], last[1])
        awsur(last[3], last[4], last[2])
    elif kind == "spline3":
        tmp = np.zeros(nxc * nyc + 1, dtype=f32)
        _spline2d(c, tmp, nxpix, nyc, nxc, nyc)
        _spline2d(tmp, c, nypix, nxc, nyc, nxc)
    return Msi(kind, nxc, nyc, fstpnt, c)


@jit
def _spline2d(data, coeff, nxpix, nvectors, len_data, len_coeff):
    """ii_spline2d: univariate B-spline coefficients of each row of data, natural
    end conditions, written transposed into coeff. Both 1-based and flat:
    data[i, j] is data[i + (j - 1) * len_data]."""
    diag = np.zeros(nxpix + 2, dtype=np.float32)
    diag[0] = np.float32(-2.0)
    diag[1] = np.float32(0.0)
    for i in range(3, nxpix + 2):
        diag[i - 1] = np.float32(1.0) / (np.float32(4.0) - diag[i - 2])
    six = np.float32(6.0)
    for j in range(1, nvectors + 1):
        for i in range(1, nxpix + 3):
            coeff[j + (i - 1) * len_coeff] = data[i + (j - 1) * len_data]
        c1 = j
        c2 = j + len_coeff
        coeff[c1] = coeff[c1] / six
        coeff[c2] = (coeff[c2] - coeff[c1]) / six
        for i in range(3, nxpix + 2):
            at = j + (i - 1) * len_coeff
            coeff[at] = diag[i - 1] * (coeff[at] - coeff[at - len_coeff])
        top = j + (nxpix + 1) * len_coeff
        n1 = j + nxpix * len_coeff
        n0 = j + (nxpix - 1) * len_coeff
        coeff[top] = ((diag[nxpix - 1] + np.float32(2.0)) * coeff[n1] - coeff[n0]
                      + coeff[top] / six) / (np.float32(1.0) + diag[nxpix]
                                             * (diag[nxpix - 1] + np.float32(2.0)))
        for i in range(nxpix + 1, 2, -1):
            at = j + (i - 1) * len_coeff
            coeff[at] = coeff[at] - diag[i - 1] * coeff[at + len_coeff]
        coeff[c1] = coeff[c1] + np.float32(2.0) * coeff[c2] - coeff[j + 2 * len_coeff]


def msivector(msi: Msi, x, y) -> np.ndarray:
    """msivector at the points (x, y), in the data's own 1-based coordinates.
    drizzle takes four corners per point, x and y four times as long."""
    x = np.asarray(x, dtype=f32)
    y = np.asarray(y, dtype=f32)
    if msi.kind == "sinc":
        taper = _taper(msi.nsinc)
        return _bisinc(msi.coeff, msi.fstpnt, msi.nxcoeff, msi.nycoeff, x, y, msi.nsinc,
                       taper)
    if msi.kind == "lsinc":
        t = msi.table
        return _bilsinc(msi.coeff, msi.fstpnt, msi.nxcoeff, msi.nycoeff, x, y, t,
                        t.shape[3], t.shape[1], t.shape[0])
    if msi.kind == "drizzle":
        if msi.xfrac >= 1.0 and msi.yfrac >= 1.0:
            return _bidriz1(msi.coeff, msi.fstpnt, msi.nxcoeff, x, y, x.size // 4,
                            f32(msi.badval))
        return _bidriz(msi.coeff, msi.fstpnt, msi.nxcoeff, x, y, x.size // 4,
                       f32(msi.xfrac), f32(msi.yfrac), f32(msi.badval))
    fn = {"nearest": _nearest, "linear": _linear, "poly3": _poly3, "poly5": _poly5,
          "spline3": _bspline3}[msi.kind]
    return fn(msi.coeff, msi.fstpnt, msi.nxcoeff, x, y)


@jit
def _nearest(coeff, first, lenc, x, y):
    out = np.empty(x.size, dtype=np.float32)
    for i in range(x.size):
        nx = int(x[i] + np.float32(0.5))
        ny = int(y[i] + np.float32(0.5))
        out[i] = coeff[first + (ny - 1) * lenc + nx]
    return out


@jit
def _linear(coeff, first, lenc, x, y):
    out = np.empty(x.size, dtype=np.float32)
    one = np.float32(1.0)
    for i in range(x.size):
        nx = int(x[i])
        ny = int(y[i])
        sx = x[i] - np.float32(nx)
        tx = one - sx
        sy = y[i] - np.float32(ny)
        ty = one - sy
        k = first + (ny - 1) * lenc + nx
        out[i] = (tx * ty * coeff[k] + sx * ty * coeff[k + 1]
                  + sy * tx * coeff[k + lenc] + sx * sy * coeff[k + lenc + 1])
    return out


@jit
def _poly3(coeff, first, lenc, x, y):
    out = np.empty(x.size, dtype=np.float32)
    one, two = np.float32(1.0), np.float32(2.0)
    sixth = np.float32(1.0) / np.float32(6.0)
    cd20 = np.zeros(4, dtype=np.float32)
    cd21 = np.zeros(4, dtype=np.float32)
    zt = np.zeros(4, dtype=np.float32)
    nxold = -1
    nyold = -1
    for i in range(x.size):
        nx = int(x[i])
        sx = x[i] - np.float32(nx)
        tx = one - sx
        sx2m1 = sx * sx - one
        tx2m1 = tx * tx - one
        ny = int(y[i])
        sy = y[i] - np.float32(ny)
        ty = one - sy
        first_row = first + (ny - 2) * lenc + nx
        index = first_row
        if nx != nxold or ny != nyold:
            for j in range(4):
                cd20[j] = sixth * (coeff[index + 1] - two * coeff[index] + coeff[index - 1])
                cd21[j] = sixth * (coeff[index + 2] - two * coeff[index + 1] + coeff[index])
                index += lenc
        index = first_row
        for j in range(4):
            zt[j] = (sx * (coeff[index + 1] + sx2m1 * cd21[j])
                     + tx * (coeff[index] + tx2m1 * cd20[j]))
            index += lenc
        cd20y = sixth * (zt[2] - two * zt[1] + zt[0])
        cd21y = sixth * (zt[3] - two * zt[2] + zt[1])
        out[i] = (sy * (zt[2] + (sy * sy - one) * cd21y)
                  + ty * (zt[1] + (ty * ty - one) * cd20y))
        nxold = nx
        nyold = ny
    return out


@jit
def _poly5(coeff, first, lenc, x, y):
    out = np.empty(x.size, dtype=np.float32)
    one, two, four, six = (np.float32(1.0), np.float32(2.0), np.float32(4.0),
                           np.float32(6.0))
    sixth = np.float32(1.0) / np.float32(6.0)
    v120 = np.float32(1.0) / np.float32(120.0)
    cd20 = np.zeros(6, dtype=np.float32)
    cd21 = np.zeros(6, dtype=np.float32)
    cd40 = np.zeros(6, dtype=np.float32)
    cd41 = np.zeros(6, dtype=np.float32)
    zt = np.zeros(6, dtype=np.float32)
    nxold = -1
    nyold = -1
    for i in range(x.size):
        nx = int(x[i])
        sx = x[i] - np.float32(nx)
        sx2 = sx * sx
        sx2m1 = sx2 - one
        sx2m4 = sx2 - four
        tx = one - sx
        tx2 = tx * tx
        tx2m1 = tx2 - one
        tx2m4 = tx2 - four
        ny = int(y[i])
        sy = y[i] - np.float32(ny)
        sy2 = sy * sy
        ty = one - sy
        ty2 = ty * ty
        first_row = first + (ny - 3) * lenc + nx
        index = first_row
        if nx != nxold or ny != nyold:
            for j in range(6):
                cd20[j] = sixth * (coeff[index + 1] - two * coeff[index] + coeff[index - 1])
                cd21[j] = sixth * (coeff[index + 2] - two * coeff[index + 1] + coeff[index])
                cd40[j] = v120 * (coeff[index - 2] - four * coeff[index - 1]
                                  + six * coeff[index] - four * coeff[index + 1]
                                  + coeff[index + 2])
                cd41[j] = v120 * (coeff[index - 1] - four * coeff[index]
                                  + six * coeff[index + 1] - four * coeff[index + 2]
                                  + coeff[index + 3])
                index += lenc
        index = first_row
        for j in range(6):
            zt[j] = (sx * (coeff[index + 1] + sx2m1 * (cd21[j] + sx2m4 * cd41[j]))
                     + tx * (coeff[index] + tx2m1 * (cd20[j] + tx2m4 * cd40[j])))
            index += lenc
        cd20y = sixth * (zt[3] - two * zt[2] + zt[1])
        cd21y = sixth * (zt[4] - two * zt[3] + zt[2])
        cd40y = v120 * (zt[0] - four * zt[1] + six * zt[2] - four * zt[3] + zt[4])
        cd41y = v120 * (zt[1] - four * zt[2] + six * zt[3] - four * zt[4] + zt[5])
        out[i] = (sy * (zt[3] + (sy2 - one) * (cd21y + (sy2 - four) * cd41y))
                  + ty * (zt[2] + (ty2 - one) * (cd20y + (ty2 - four) * cd40y)))
        nxold = nx
        nyold = ny
    return out


@jit
def _bspline3(coeff, first, lenc, x, y):
    out = np.empty(x.size, dtype=np.float32)
    one, three = np.float32(1.0), np.float32(3.0)
    bx = np.zeros(4, dtype=np.float32)
    by = np.zeros(4, dtype=np.float32)
    for i in range(x.size):
        nx = int(x[i])
        sx = x[i] - np.float32(nx)
        tx = one - sx
        ny = int(y[i])
        sy = y[i] - np.float32(ny)
        ty = one - sy
        bx[0] = tx * tx * tx
        bx[1] = one + tx * (three + tx * (three - three * tx))
        bx[2] = one + sx * (three + sx * (three - three * sx))
        bx[3] = sx * sx * sx
        by[0] = ty * ty * ty
        by[1] = one + ty * (three + ty * (three - three * ty))
        by[2] = one + sy * (three + sy * (three - three * sy))
        by[3] = sy * sy * sy
        first_row = first + (ny - 2) * lenc + nx
        accum = np.float32(0.0)
        index = first_row
        for j in range(4):
            s = (coeff[index - 1] * bx[0] + coeff[index] * bx[1]
                 + coeff[index + 1] * bx[2] + coeff[index + 2] * bx[3])
            accum = accum + s * by[j]
            index += lenc
        out[i] = accum
    return out


# ------------------------------------------------- sinc, lsinc, drizzle

def _taper(nsinc: int) -> np.ndarray:
    """ii_bisinc's taper, with the alternating sign."""
    f = np.float32
    nconv = 2 * nsinc + 1
    sconst = f(f(HALFPI / f(nsinc)) * f(HALFPI / f(nsinc)))
    a2, a4 = f(-0.49670), f(0.03705)
    sdx = f(1.0) if nsinc % 2 == 0 else f(-1.0)
    out = np.zeros(nconv, dtype=f)
    for j in range(-nsinc, nsinc + 1):
        dx2 = f(f(sconst * f(j)) * f(j))
        t = f(f(f(1.0) + f(a2 * dx2)) + f(f(a4 * dx2) * dx2))
        out[j + nsinc] = f(sdx * f(t * t))
        sdx = f(-sdx)
    return out


@jit
def _nint(v):
    if v >= 0:
        return int(np.floor(np.float64(v) + 0.5))
    return -int(np.floor(0.5 - np.float64(v)))


@jit
def _bisinc(coeff, first, lenc, lena, x, y, nsinc, taper):
    f = np.float32
    nconv = 2 * nsinc + 1
    out = np.empty(x.size, dtype=f)
    ac = np.empty(nconv, dtype=f)
    ar = np.empty(nconv, dtype=f)
    mind = f(0.001)
    for i in range(x.size):
        nx = _nint(x[i])
        ny = _nint(y[i])
        if nx < 1 or nx > lenc or ny < 1 or ny > lena:
            out[i] = f(0.0)
            continue
        dx = f(x[i] - f(nx))
        dy = f(y[i] - f(ny))
        if abs(dx) < mind and abs(dy) < mind:
            out[i] = coeff[first + (ny - 1) * lenc + nx]
            continue
        dxn = f(f(1 + nsinc) + dx)
        dyn = f(f(1 + nsinc) + dy)
        sumx = f(0.0)
        sumy = f(0.0)
        for j in range(1, nconv + 1):
            ax = f(dxn - f(j))
            ay = f(dyn - f(j))
            if ax == 0.0:
                px = f(1.0)
            elif dx == 0.0:
                px = f(0.0)
            else:
                px = f(taper[j - 1] / ax)
            if ay == 0.0:
                py = f(1.0)
            elif dy == 0.0:
                py = f(0.0)
            else:
                py = f(taper[j - 1] / ay)
            ac[j - 1] = px
            ar[j - 1] = py
            sumx = f(sumx + px)
            sumy = f(sumy + py)
        minj = max(1, ny - nsinc)
        maxj = min(lena, ny + nsinc)
        mink = max(1, nx - nsinc)
        maxk = min(lenc, nx + nsinc)
        z = f(0.0)
        for j in range(ny - nsinc, ny + nsinc + 1):
            if j < minj:
                base = first
            elif j <= maxj:
                base = first + (j - 1) * lenc
            else:
                base = first + (lena - 1) * lenc
            total = f(0.0)
            for k in range(nx - nsinc, nx + nsinc + 1):
                if k < mink:
                    kk = 1
                elif k <= maxk:
                    kk = k
                else:
                    kk = lenc
                total = f(total + f(ac[k - nx + nsinc] * coeff[base + kk]))
            z = f(z + f(ar[j - ny + nsinc] * total))
        out[i] = f(f(z / sumx) / sumy)
    return out


@jit
def _bilsinc(coeff, first, lenc, lena, x, y, table, nconv, nxincr, nyincr):
    f = np.float32
    nsinc = (nconv - 1) // 2
    out = np.empty(x.size, dtype=f)
    for i in range(x.size):
        xc = _nint(x[i])
        yc = _nint(y[i])
        if xc < 1 or xc > lenc or yc < 1 or yc > lena:
            out[i] = f(0.0)
            continue
        dx = f(x[i] - f(xc))
        dy = f(y[i] - f(yc))
        lutx = 1 if nxincr == 1 else _nint(f(f(-dx + f(0.5)) * f(nxincr - 1))) + 1
        luty = 1 if nyincr == 1 else _nint(f(f(-dy + f(0.5)) * f(nyincr - 1))) + 1
        minj = max(1, yc - nsinc)
        maxj = min(lena, yc + nsinc)
        mink = max(1, xc - nsinc)
        maxk = min(lenc, xc + nsinc)
        z = f(0.0)
        for j in range(yc - nsinc, yc + nsinc + 1):
            if j < minj:
                base = first
            elif j <= maxj:
                base = first + (j - 1) * lenc
            else:
                base = first + (lena - 1) * lenc
            total = f(0.0)
            for k in range(xc - nsinc, xc + nsinc + 1):
                if k < mink:
                    kk = 1
                elif k <= maxk:
                    kk = k
                else:
                    kk = lenc
                total = f(total + f(table[luty - 1, lutx - 1, j - yc + nsinc,
                                          k - xc + nsinc] * coeff[base + kk]))
            z = f(z + total)
        out[i] = z
    return out


@jit
def _bidriz1(coeff, first, lenc, x, y, npts, badval):
    f = np.float32
    out = np.empty(npts, dtype=f)
    px = np.empty(5, dtype=f)
    py = np.empty(5, dtype=f)
    zero, one, half = f(0.0), f(1.0), f(0.5)
    for i in range(npts):
        b = 4 * i
        nearax = _nint(min(x[b], x[b + 1], x[b + 2], x[b + 3]))
        nearbx = _nint(max(x[b], x[b + 1], x[b + 2], x[b + 3]))
        nearay = _nint(min(y[b], y[b + 1], y[b + 2], y[b + 3]))
        nearby = _nint(max(y[b], y[b + 1], y[b + 2], y[b + 3]))
        accum = f(0.0)
        waccum = f(0.0)
        for jj in range(nearay, nearby + 1):
            index = first + (jj - 1) * lenc
            for kk in range(4):
                py[kk] = f(f(y[b + kk] - f(jj)) + half)
            py[4] = py[0]
            for ii in range(nearax, nearbx + 1):
                for kk in range(4):
                    px[kk] = f(f(x[b + kk] - f(ii)) + half)
                px[4] = px[0]
                ovlap = f(0.0)
                for kk in range(4):
                    dx = f(px[kk + 1] - px[kk])
                    if dx == 0.0:
                        continue
                    if px[kk] < px[kk + 1]:
                        xmin, xmax = px[kk], px[kk + 1]
                    else:
                        xmin, xmax = px[kk + 1], px[kk]
                    if xmin >= one or xmax <= zero:
                        continue
                    xmin = max(xmin, zero)
                    xmax = min(xmax, one)
                    negdx = dx < 0.0
                    m = f(f(py[kk + 1] - py[kk]) / dx)
                    c = f(py[kk] - f(m * px[kk]))
                    ymin = f(f(m * xmin) + c)
                    ymax = f(f(m * xmax) + c)
                    if ymin <= zero and ymax <= zero:
                        continue
                    if ymin < zero:
                        ymin = zero
                        xmin = f(-c / m)
                    if ymax < zero:
                        ymax = zero
                        xmax = f(-c / m)
                    if ymin >= one and ymax >= one:
                        if negdx:
                            ovlap = f(ovlap + f(xmin - xmax))
                        else:
                            ovlap = f(ovlap + f(xmax - xmin))
                    elif ymin <= one and ymax <= one:
                        if negdx:
                            ovlap = f(ovlap + f(f(half * f(xmin - xmax)) * f(ymax + ymin)))
                        else:
                            ovlap = f(ovlap + f(f(half * f(xmax - xmin)) * f(ymax + ymin)))
                    else:
                        xtop = f(f(one - c) / m)
                        if ymin < one:
                            t = f(f(f(half * f(xtop - xmin)) * f(one + ymin)) + f(xmax - xtop))
                        else:
                            t = f(f(f(half * f(xmax - xtop)) * f(one + ymax)) + f(xtop - xmin))
                        ovlap = f(ovlap - t) if negdx else f(ovlap + t)
                accum = f(accum + f(coeff[index + ii] * ovlap))
                waccum = f(waccum + ovlap)
        out[i] = badval if waccum == 0.0 else f(accum / waccum)
    return out


@jit
def _bidriz(coeff, first, lenc, x, y, npts, xfrac, yfrac, badval):
    f = np.float32
    out = np.empty(npts, dtype=f)
    px = np.empty(5, dtype=f)
    py = np.empty(5, dtype=f)
    zero, one, half = f(0.0), f(1.0), f(0.5)
    dxfrac = max(zero, min(one, f(one - xfrac)))
    hxfrac = max(zero, min(half, f(dxfrac / f(2.0))))
    dhxfrac = max(half, min(one, f(one - hxfrac)))
    dyfrac = max(zero, min(one, f(one - yfrac)))
    hyfrac = max(zero, min(half, f(dyfrac / f(2.0))))
    dhyfrac = max(half, min(one, f(one - hyfrac)))
    for i in range(npts):
        b = 4 * i
        nearax = _nint(min(x[b], x[b + 1], x[b + 2], x[b + 3]))
        nearbx = _nint(max(x[b], x[b + 1], x[b + 2], x[b + 3]))
        nearay = _nint(min(y[b], y[b + 1], y[b + 2], y[b + 3]))
        nearby = _nint(max(y[b], y[b + 1], y[b + 2], y[b + 3]))
        accum = f(0.0)
        waccum = f(0.0)
        for jj in range(nearay, nearby + 1):
            index = first + (jj - 1) * lenc
            for kk in range(4):
                py[kk] = f(f(y[b + kk] - f(jj)) + half)
            py[4] = py[0]
            for ii in range(nearax, nearbx + 1):
                for kk in range(4):
                    px[kk] = f(f(x[b + kk] - f(ii)) + half)
                px[4] = px[0]
                ovlap = f(0.0)
                for kk in range(4):
                    dx = f(px[kk + 1] - px[kk])
                    if dx == 0.0:
                        continue
                    if px[kk] < px[kk + 1]:
                        xmin, xmax = px[kk], px[kk + 1]
                    else:
                        xmin, xmax = px[kk + 1], px[kk]
                    if xmin >= dhxfrac or xmax <= hxfrac:
                        continue
                    xmin = max(xmin, hxfrac)
                    xmax = min(xmax, dhxfrac)
                    negdx = dx < 0.0
                    m = f(f(py[kk + 1] - py[kk]) / dx)
                    c = f(py[kk] - f(m * px[kk]))
                    ymin = f(f(m * xmin) + c)
                    ymax = f(f(m * xmax) + c)
                    if ymin <= hyfrac and ymax <= hyfrac:
                        continue
                    if ymin < hyfrac:
                        ymin = hyfrac
                        xmin = f(f(hyfrac - c) / m)
                    if ymax < hyfrac:
                        ymax = hyfrac
                        xmax = f(f(hyfrac - c) / m)
                    if ymin >= dhyfrac and ymax >= dhyfrac:
                        if negdx:
                            ovlap = f(ovlap + f(f(xmin - xmax) * yfrac))
                        else:
                            ovlap = f(ovlap + f(f(xmax - xmin) * yfrac))
                    elif ymin <= dhyfrac and ymax <= dhyfrac:
                        s = f(f(ymax + ymin) - dyfrac)
                        if negdx:
                            ovlap = f(ovlap + f(f(half * f(xmin - xmax)) * s))
                        else:
                            ovlap = f(ovlap + f(f(half * f(xmax - xmin)) * s))
                    else:
                        xtop = f(f(dhyfrac - c) / m)
                        three = f(f(3.0) * hyfrac)
                        if ymin < dhyfrac:
                            t = f(f(f(half * f(xtop - xmin)) * f(f(ymin + one) - three))
                                  + f(f(xmax - xtop) * yfrac))
                        else:
                            t = f(f(f(half * f(xmax - xtop)) * f(f(ymax + one) - three))
                                  + f(f(xtop - xmin) * yfrac))
                        ovlap = f(ovlap - t) if negdx else f(ovlap + t)
                accum = f(accum + f(coeff[index + ii] * ovlap))
                waccum = f(waccum + ovlap)
        out[i] = badval if waccum == 0.0 else f(accum / waccum)
    return out
