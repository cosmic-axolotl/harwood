"""IRAF's polyfit, and surfit's report.

polyfit is Bevington's REGRES and MATINV, in single precision but for the sums: ported here
sum by sum, so that where they are good the digits are IRAF's. They are often not good. The
powers of x are not scaled, and with an x of 5000, or a high order, the curve is not near the
points; the determinant, a real, underflows, and the answer is zeros. So each fit is also
done in double precision over Legendre polynomials, turned into powers of x with exact
fractions, and when the two are not the same fit that one is given.

From iraf-community 2.18: pkg/utilities/t_polyfit.x, pfregres.f and t_surfit.x,
math/bevington/matinv.f, math/gsurfit/gserrors.gx. See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from . import gsurfit, iraffmt
from .jit import jit

real = np.float32
UNDEFINED = -99999.0
MODES = {"uniform": 0, "instrumental": 1, "statistical": -1}
#: REGRES's arrays have ten terms.
MAX_REGRES = 10


@dataclass
class Fit:
    """y = a[0] + a[1] x + a[2] x**2 ..., with what REGRES says about it."""

    a: list[float]
    sigma: list[float]
    yfit: np.ndarray
    chisqr: float
    ftest: float | None         # None: undefined
    rmul: float | None
    stdev: float
    double: bool = False        # IRAF's single precision was not enough


@jit
def _power(x, n):
    """f2c's pow_ri: a real to an integer, in double and then rounded."""
    base, out = np.float64(x), 1.0
    while True:
        if n & 1:
            out *= base
        n >>= 1
        if n == 0:
            return real(out)
        base *= base


@jit
def _matinv(array, norder):
    det = real(1.0)
    ik, jk = np.zeros(norder, np.int64), np.zeros(norder, np.int64)
    for k in range(norder):
        while True:
            amax = 0.0
            for i in range(k, norder):
                for j in range(k, norder):
                    if abs(amax) - abs(array[i, j]) <= 0.0:
                        amax, ik[k], jk[k] = array[i, j], i, j
            if amax == 0.0 or not np.isfinite(amax):
                return real(0.0)
            i, j = ik[k], jk[k]
            if i > k:
                for m in range(norder):
                    save = array[k, m]
                    array[k, m] = array[i, m]
                    array[i, m] = -save
            if j > k:
                for m in range(norder):
                    save = array[m, k]
                    array[m, k] = array[m, j]
                    array[m, j] = -save
            break
        for i in range(norder):
            if i != k:
                array[i, k] = -array[i, k] / amax
        for i in range(norder):
            for j in range(norder):
                if i != k and j != k:
                    array[i, j] = array[i, j] + array[i, k] * array[k, j]
        for j in range(norder):
            if j != k:
                array[k, j] = array[k, j] / amax
        array[k, k] = 1.0 / amax
        det = real(np.float64(det) * amax)
    for k in range(norder - 1, -1, -1):
        j = ik[k]
        if j > k:
            for i in range(norder):
                save = array[i, k]
                array[i, k] = -array[i, j]
                array[i, j] = save
        i = jk[k]
        if i > k:
            for j in range(norder):
                save = array[k, j]
                array[k, j] = -array[i, j]
                array[i, j] = save
    return det


@jit
def _regres(x, y, sigmay, nterms, mode):
    """pfregs. a[0] and sigma[0] are its a0 and sigma0; None of it is good if det is 0."""
    npts = x.size
    one = real(1.0)
    f = np.empty((nterms, npts), np.float32)
    for j in range(nterms):
        for i in range(npts):
            f[j, i] = _power(x[i], j + 1)
    weight = np.empty(npts, np.float32)
    total, ymean, chisq, sigma = 0.0, 0.0, 0.0, 0.0
    xmean, sigmax = np.zeros(nterms), np.zeros(nterms)
    r = np.zeros(nterms, np.float32)
    a, sigmaa = np.zeros(nterms + 1, np.float32), np.zeros(nterms + 1, np.float32)
    yfit = np.zeros(npts, np.float32)
    array = np.zeros((nterms, nterms))
    stats = np.zeros(3, np.float32)             # chisqr, ftest, rmul
    for i in range(npts):
        if mode > 0:
            weight[i] = one / real(sigmay[i] * sigmay[i])
        elif mode == 0 or y[i] == real(0.0):
            weight[i] = one
        else:
            weight[i] = one / abs(y[i])
        total += np.float64(weight[i])
        ymean += np.float64(real(weight[i] * y[i]))
        for j in range(nterms):
            xmean[j] += np.float64(real(weight[i] * f[j, i]))
    ymean /= total
    xmean /= total
    fnpts = real(npts)
    wmean = real(total / np.float64(fnpts))
    for i in range(npts):
        weight[i] = weight[i] / wmean
    for i in range(npts):
        w = np.float64(weight[i])
        dy = np.float64(y[i]) - ymean
        sigma += w * (dy * dy)
        for j in range(nterms):
            dj = np.float64(f[j, i]) - xmean[j]
            sigmax[j] += w * (dj * dj)
            r[j] = real(np.float64(r[j]) + w * dj * dy)
            for k in range(j + 1):
                array[j, k] += w * dj * (np.float64(f[k, i]) - xmean[k])
    free1 = np.float64(real(npts - 1))
    sigma = np.sqrt(sigma / free1)
    for j in range(nterms):
        sigmax[j] = np.sqrt(sigmax[j] / free1)
    if sigma == 0.0 or np.any(sigmax == 0.0):
        return False, a, sigmaa, yfit, stats
    for j in range(nterms):
        r[j] = real(np.float64(r[j]) / (free1 * sigmax[j] * sigma))
        for k in range(j + 1):
            array[j, k] = array[j, k] / (free1 * sigmax[j] * sigmax[k])
            array[k, j] = array[j, k]
    if _matinv(array, nterms) == real(0.0):
        return False, a, sigmaa, yfit, stats
    a0 = real(ymean)
    for j in range(nterms):
        term = real(0.0)
        for k in range(nterms):
            term = real(np.float64(term) + np.float64(r[k]) * array[j, k])
        term = real(np.float64(term) * sigma / sigmax[j])
        a[j + 1] = term
        a0 = real(np.float64(a0) - np.float64(term) * xmean[j])
        for i in range(npts):
            yfit[i] = yfit[i] + real(term * f[j, i])
    a[0] = a0
    for i in range(npts):
        yfit[i] = yfit[i] + a0
        d = real(y[i] - yfit[i])
        chisq += np.float64(real(weight[i] * real(d * d)))
    freen = real(npts - nterms - 1)
    chisqr = real(0.0)
    if npts > nterms + 1:
        chisqr = real(chisq * np.float64(wmean) / np.float64(freen))
    varnce = chisqr if mode == 0 else one / wmean
    v, rmul = np.float64(varnce), real(0.0)
    for j in range(nterms):
        s = real(array[j, j] * v / (free1 * (sigmax[j] * sigmax[j])))
        sigmaa[j + 1] = real(np.sqrt(np.float64(s))) if s > real(0.0) else real(0.0)
        rmul = real(np.float64(rmul)
                    + np.float64(real(a[j + 1] * r[j])) * sigmax[j] / sigma)
    ftest = real(UNDEFINED)
    if rmul < real(0.0) or rmul > one:
        rmul = real(UNDEFINED)
    elif rmul < one and npts > nterms + 1:
        ftest = real(real(rmul / real(nterms)) / real(real(one - rmul) / freen))
        rmul = real(np.sqrt(np.float64(rmul)))
    sigma0 = real(varnce / fnpts)
    for j in range(nterms):
        for k in range(nterms):
            sigma0 = real(np.float64(sigma0) + v * xmean[j] * xmean[k] * array[j, k]
                          / (free1 * sigmax[j] * sigmax[k]))
    sigmaa[0] = real(np.sqrt(np.float64(sigma0))) if sigma0 > real(0.0) else real(0.0)
    stats[0], stats[1], stats[2] = chisqr, ftest, rmul
    return True, a, sigmaa, yfit, stats


def _single(x, y, sigy, order: int, mode: int) -> Fit | None:
    with np.errstate(all="ignore"):
        xs, ys, ss = (np.asarray(v, dtype=np.float64).astype(np.float32) for v in (x, y, sigy))
        good, a, sigma, yfit, (chisqr, ftest, rmul) = _regres(xs, ys, ss, order, mode)
        if not good or not (np.isfinite(a).all() and np.isfinite(sigma).all()):
            return None
        n = len(xs)
        if mode:
            total = real(0.0)
            for d in (ys - yfit):
                total = real(total + real(d * d))
            stdev = np.sqrt(real(total / real(n - 1)))
        else:
            stdev = np.sqrt(real(real(real(n - order - 1) * chisqr) / real(n - 1)))
    return Fit([float(v) for v in a], [float(v) for v in sigma], yfit, float(chisqr),
               None if ftest == real(UNDEFINED) else float(ftest),
               None if rmul == real(UNDEFINED) else float(rmul), float(stdev))


def _to_powers(order: int, middle: Fraction, half: Fraction) -> list[list[Fraction]]:
    """[i][k]: how much x**i there is in the Legendre polynomial k of (x - middle) / half."""
    def times_t(p):
        out = [Fraction(0)] * (len(p) + 1)
        for i, c in enumerate(p):
            out[i] -= c * middle / half
            out[i + 1] += c / half
        return out

    polys = [[Fraction(1)], times_t([Fraction(1)])]
    for k in range(1, order):
        up, down = times_t(polys[k]), polys[k - 1]
        polys.append([((2 * k + 1) * c - (k * down[i] if i < len(down) else 0)) / (k + 1)
                      for i, c in enumerate(up)])
    return [[polys[k][i] if i < len(polys[k]) else Fraction(0) for k in range(order + 1)]
            for i in range(order + 1)]


def _double(x, y, sigy, order: int, mode: int) -> Fit:
    x, y, sigy = (np.asarray(v, dtype=np.float64) for v in (x, y, sigy))
    n = len(x)
    if mode > 0:
        w = 1.0 / sigy ** 2
    elif mode < 0:
        w = 1.0 / np.abs(np.where(y == 0.0, 1.0, y))
    else:
        w = np.ones(n)
    low, high = Fraction(float(x.min())), Fraction(float(x.max()))
    middle, half = (low + high) / 2, (high - low) / 2
    base = np.polynomial.legendre.legvander((x - float(middle)) / float(half), order)
    root = np.sqrt(w)
    q, r = np.linalg.qr(base * root[:, None])
    # From the mean of y, so that a constant list leaves nothing for the slopes.
    ymean = float(np.sum(w * y) / np.sum(w))
    legendre = np.linalg.solve(r, q.T @ (root * (y - ymean)))
    yfit = base @ legendre + ymean
    turn = _to_powers(order, middle, half)
    a = [float(sum((t * Fraction(float(c)) for t, c in zip(row, legendre, strict=True)),
                   Fraction(ymean if i == 0 else 0.0))) for i, row in enumerate(turn)]
    residual = y - yfit
    left, spread = float(np.sum(w * residual ** 2)), float(np.sum(w * (y - ymean) ** 2))
    free = n - order - 1
    chisqr = left / free if free else 0.0
    spreads = np.linalg.norm(np.array([[float(t) for t in row] for row in turn])
                             @ np.linalg.inv(r), axis=1)
    sigma = spreads * (1.0 if mode else np.sqrt(chisqr))
    share = min(left / spread, 1.0) if spread else None
    ftest = None
    if share is not None and free and share > 1e-14:
        ftest = ((1.0 - share) / order) / (share / free)
    return Fit(a, [float(s) for s in sigma], yfit, chisqr, ftest,
               None if share is None else float(np.sqrt(1.0 - share)),
               float(np.sqrt(np.sum(residual ** 2) / (n - 1))), double=True)


def _same(one: Fit, two: Fit, x, y) -> bool:
    """The coefficients within a hundredth of their errors, and the errors within one per
    cent; or what is left is only the rounding of reals."""
    reach, size = max(abs(v) for v in x), max(abs(v) for v in y)
    for i, (a, b, s, t) in enumerate(zip(one.a, two.a, one.sigma, two.sigma, strict=True)):
        rounding = 1e-5 * size / reach ** i
        if abs(a - b) > 0.01 * t + rounding or abs(s - t) > 0.01 * t + rounding:
            return False
    return True


def polyfit(x, y, sigy, order: int, weighting: str = "uniform") -> Fit:
    """The polynomial through a list. x must have more than `order` different values."""
    mode = MODES[weighting]
    good = _double(x, y, sigy, order, mode)
    iraf = _single(x, y, sigy, order, mode) if order <= MAX_REGRES else None
    return iraf if iraf is not None and _same(iraf, good, x, y) else good


def _r(value: float | None, width: int, digits: int | None = None) -> str:
    return iraffmt.printf(float(real(value)), "g", digits, width).rjust(width)


def report(fit: Fit, x, y, sigy, verbose: bool, listdata: bool) -> list[str]:
    """t_polyfit.x's lines."""
    out = []
    if not listdata:
        out = ["  ".join(_r(v, 12, 7) for v in row) for row in (fit.a, fit.sigma)]
        if verbose:
            chi = f"chi sqr: {_r(fit.chisqr, 7)}"
            how = "UNDEF" if fit.rmul is None else _r(fit.rmul, 7)
            if fit.ftest is None:
                out += ["", f"{chi}  ftest: UNDEF   correlation: {how}"]
            else:
                out += ["", f"{chi}   ftest: {_r(fit.ftest, 7)}   correlation: {how}"]
            out += [f" nr pts: {_r(len(x), 7)}   std dev res: "
                    f"{iraffmt.printf(float(real(fit.stdev)), 'g', 6)}", "",
                    "x(data)     y(calc)     y(data)     sigy(data)"]
    if verbose or listdata:
        out += ["     ".join(_r(v, 7) for v in row)
                for row in zip(x, fit.yfit, y, sigy, strict=True)]
    return out


# ------------------------------------------------------------- surfit

XTERMS = {"none": gsurfit.XNONE, "full": gsurfit.XFULL, "half": gsurfit.XHALF}


def surface_errors(sf: gsurfit.Surface, z, w, zfit) -> tuple[float, np.ndarray]:
    """dgserrors: the reduced chi square, and the error of each coefficient, scaled by the
    scatter of the points when every weight is 1. (IRAF looks for that in whether the two sums
    are within 1.2e-7, which a list of fluxes always is.)"""
    z, w = np.asarray(z, dtype=float), np.asarray(w, dtype=float)
    chisq = 0.0
    for v in (z - zfit) ** 2 * w:
        chisq += float(v)
    n = sf.ncoeff
    free = sf.npts - n
    chisqr = chisq / free if free > 0 else 0.0
    variance = chisqr if np.all(w == 1.0) else 1.0
    fac, _ = gsurfit._chofac(sf.matrix, n, n)
    errors = np.zeros(n)
    for i in range(n):
        unit = np.zeros(n)
        unit[i] = 1.0
        value = float(gsurfit._choslv(fac, n, n, unit)[i])
        errors[i] = np.sqrt(value * variance) if value >= 0.0 else 0.0
    return chisqr, errors


def powers(sf: gsurfit.Surface) -> list[tuple[int, int]]:
    """The powers of x and y of each coefficient, in their order."""
    out, width = [], sf.xorder
    most = max(sf.xorder + 1, sf.yorder + 1)
    for k in range(1, sf.yorder + 1):
        out += [(j, k - 1) for j in range(width)]
        if sf.xterms == gsurfit.XNONE:
            width = 1
        elif sf.xterms == gsurfit.XHALF and k + sf.xorder + 1 > most:
            width -= 1
    return out


def g8(value: float) -> str:
    """%8.6g of a double."""
    return iraffmt.printf(float(value), "g", 6, 8, double=True).rjust(8)
