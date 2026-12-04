"""The PSF's analytic part and its use: daolib/profile.x, erf.x, bicubic.x, usepsf.x.

dp_profile integrates the function over the pixel by Gauss-Legendre quadrature (4, 3
or 2 points by how high it is there, one point in the far wings); daoerf does the
same for a Gaussian in one coordinate; bicubic interpolates the look-up tables;
dp_usepsf adds the tables, weighted by the star's place on the frame (VARORDER) and,
with FEXPAND, by its place within the pixel.

Each line is IRAF's operation for operation in single precision. The parameter
vector `par` and the derivative vector `term` are float32 arrays; positions in the
look-up tables are IRAF's 1-based ones, the tables held as psf[k, y, x].

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math

import numpy as np

from ..jit import jit

f32 = np.float32

FCTN_GAUSS = 1
FCTN_LORENTZ = 2
FCTN_MOFFAT15 = 3
FCTN_MOFFAT25 = 4
FCTN_PENNY1 = 5
FCTN_PENNY2 = 6
FCTN_AUTO = 7
FUNCTIONS = ("gauss", "lorentz", "moffat15", "moffat25", "penny1", "penny2", "auto")
#: Parameters of each function, as dp_fitsetup counts them.
NPARAMS = {FCTN_GAUSS: 2, FCTN_LORENTZ: 3, FCTN_MOFFAT15: 4, FCTN_MOFFAT25: 4,
           FCTN_PENNY1: 4, FCTN_PENNY2: 5}
MAX_NEXPTERMS = 11

#: Gauss-Legendre abscissae and weights for 1 to 4 points, d[i, npt-1] (DATA in real).
_D = np.array([[0.0, 0.0, 0.0, 0.0],
               [-0.28867513, 0.28867513, 0.0, 0.0],
               [-0.38729833, 0.0, 0.38729833, 0.0],
               [-0.43056816, -0.16999052, 0.16999052, 0.43056816]], dtype=f32).T.copy()
_W = np.array([[1.0, 0.0, 0.0, 0.0],
               [0.5, 0.5, 0.0, 0.0],
               [0.27777778, 0.44444444, 0.27777778, 0.0],
               [0.17392742, 0.32607258, 0.32607258, 0.17392742]], dtype=f32).T.copy()


@jit
def _npt(func):
    """How many quadrature points a function this high asks for (0: one, in the wings;
    -1: nothing at all)."""
    if func >= f32(0.046):
        return 4
    if func >= f32(0.0022):
        return 3
    if func >= f32(0.0001):
        return 2
    if func >= f32(1.0e-10):
        return 0
    return -1


@jit
def daoerf(xin, x0, beta):
    """daoerf: a Gaussian of half-width at half maximum `beta` integrated over the
    pixel at xin; with its derivatives by x0 and by beta."""
    d, w = _D, _W
    betasq = f32(beta * beta)
    deltax = f32(xin - x0)
    erfval = f32(0.0)
    dfdx0 = f32(0.0)
    dfdbet = f32(0.0)
    xsq = f32(deltax * deltax)
    f = f32(xsq / betasq)
    if f > f32(34.0):
        return erfval, dfdx0, dfdbet
    f = f32(math.exp(np.float64(f32(f32(-0.6931472) * f))))
    npt = _npt(f)
    if npt == 0:
        erfval = f
        dfdx0 = f32(f32(f32(f32(1.3862944) * deltax) * f) / betasq)
        dfdbet = f32(f32(f32(f32(1.3862944) * xsq) * f) / f32(betasq * beta))
        return erfval, dfdx0, dfdbet
    if npt < 0:
        return erfval, dfdx0, dfdbet
    for i in range(npt):
        x = f32(deltax + d[i, npt - 1])
        xsq = f32(x * x)
        f = f32(math.exp(np.float64(f32(f32(f32(-0.6931472) * xsq) / betasq))))
        wf = f32(w[i, npt - 1] * f)
        erfval = f32(erfval + wf)
        dfdx0 = f32(dfdx0 + f32(x * wf))
        dfdbet = f32(dfdbet + f32(xsq * wf))
    dfdx0 = f32(f32(f32(1.3862944) * dfdx0) / betasq)
    dfdbet = f32(f32(f32(1.3862944) * dfdbet) / f32(betasq * beta))
    return erfval, dfdx0, dfdbet


@jit
def _moffat(alpha, cutoff, dx, dy, par, term, ideriv):
    d, w = _D, _W
    profile = f32(0.0)
    dhdxc = f32(0.0)
    dhdyc = f32(0.0)
    p1sq = f32(par[0] * par[0])
    p2sq = f32(par[1] * par[1])
    p1p2 = f32(par[0] * par[1])
    xy = f32(dx * dy)
    if ideriv > 0:
        for k in range(4):
            term[k] = f32(0.0)
    denom = f32(f32(1.0) + f32(alpha * f32(f32(f32(f32(dx * dx) / p1sq)
                                             + f32(f32(dy * dy) / p2sq)) + f32(xy * par[2]))))
    if denom > cutoff:
        return profile, dhdxc, dhdyc
    func = f32(1.0 / (np.float64(p1p2) * math.pow(np.float64(denom), np.float64(par[3]))))
    npt = _npt(func)
    if npt == 0:
        profile = f32(f32(par[3] - f32(1.0)) * func)
        p4fod = f32(f32(f32(par[3] * alpha) * profile) / denom)
        dhdxc = f32(p4fod * f32(f32(f32(f32(2.0) * dx) / p1sq) + f32(dy * par[2])))
        dhdyc = f32(p4fod * f32(f32(f32(f32(2.0) * dy) / p2sq) + f32(dx * par[2])))
        if ideriv > 0:
            term[0] = f32(f32(f32(f32(f32(f32(2.0) * p4fod) * f32(dx * dx)) / p1sq)
                              - profile) / par[0])
            term[1] = f32(f32(f32(f32(f32(f32(2.0) * p4fod) * f32(dy * dy)) / p2sq)
                              - profile) / par[1])
            term[2] = f32(-p4fod * xy)
            inv = np.float64(f32(f32(1.0) / f32(par[3] - f32(1.0))))
            term[3] = f32(np.float64(profile) * (inv - math.log(np.float64(denom))))
        return profile, dhdxc, dhdyc
    if npt < 0:
        return profile, dhdxc, dhdyc
    x = np.empty(4, dtype=np.float32)
    p1xsq = np.empty(4, dtype=np.float32)
    for ix in range(npt):
        x[ix] = f32(dx + d[ix, npt - 1])
        p1xsq[ix] = f32(f32(x[ix] * x[ix]) / p1sq)
    c4 = f32(f32(1.0) / f32(par[3] - f32(1.0)))
    for iy in range(npt):
        y = f32(dy + d[iy, npt - 1])
        p2ysq = f32(f32(y * y) / p2sq)
        for ix in range(npt):
            wt = f32(w[iy, npt - 1] * w[ix, npt - 1])
            xy = f32(x[ix] * y)
            denom = f32(f32(1.0) + f32(alpha * f32(f32(p1xsq[ix] + p2ysq) + f32(xy * par[2]))))
            func = f32(np.float64(f32(par[3] - f32(1.0)))
                       / (np.float64(p1p2) * math.pow(np.float64(denom), np.float64(par[3]))))
            p4fod = f32(f32(f32(par[3] * alpha) * func) / denom)
            wp4fod = f32(wt * p4fod)
            wf = f32(wt * func)
            profile = f32(profile + wf)
            dhdxc = f32(dhdxc + f32(wp4fod * f32(f32(f32(f32(2.0) * x[ix]) / p1sq)
                                                  + f32(y * par[2]))))
            dhdyc = f32(dhdyc + f32(wp4fod * f32(f32(f32(f32(2.0) * y) / p2sq)
                                                  + f32(x[ix] * par[2]))))
            if ideriv > 0:
                term[0] = f32(term[0] + f32(f32(f32(f32(f32(2.0) * wp4fod) * p1xsq[ix]) - wf)
                                            / par[0]))
                term[1] = f32(term[1] + f32(f32(f32(f32(f32(2.0) * wp4fod) * p2ysq) - wf)
                                            / par[1]))
                term[2] = f32(term[2] - f32(wp4fod * xy))
                term[3] = f32(np.float64(term[3]) + np.float64(wf)
                              * (np.float64(c4) - math.log(np.float64(denom))))
    return profile, dhdxc, dhdyc


@jit
def _penny1(dx, dy, par, term, ideriv):
    d, w = _D, _W
    profile = f32(0.0)
    dhdxc = f32(0.0)
    dhdyc = f32(0.0)
    p1sq = f32(par[0] * par[0])
    p2sq = f32(par[1] * par[1])
    onemp3 = f32(f32(1.0) - par[2])
    xy = f32(dx * dy)
    if ideriv > 0:
        for k in range(4):
            term[k] = f32(0.0)
    rsq = f32(f32(f32(dx * dx) / p1sq) + f32(f32(dy * dy) / p2sq))
    if rsq > f32(1.0e10):
        return profile, dhdxc, dhdyc
    f = f32(f32(1.0) / f32(f32(1.0) + rsq))
    rsq = f32(rsq + f32(xy * par[3]))
    if rsq < f32(34.0):
        e = f32(math.exp(np.float64(f32(f32(-0.6931472) * rsq))))
        func = f32(f32(par[2] * e) + f32(onemp3 * f))
    else:
        e = f32(0.0)
        func = f32(onemp3 * f)
    npt = _npt(func)
    if npt == 0:
        profile = func
        dfby = f32(onemp3 * f32(f * f))
        deby = f32(f32(f32(0.6931472) * par[2]) * e)
        dbyx0 = f32(f32(f32(2.0) * dx) / p1sq)
        dbyy0 = f32(f32(f32(2.0) * dy) / p2sq)
        dhdxc = f32(f32(deby * f32(dbyx0 + f32(dy * par[3]))) + f32(dfby * dbyx0))
        dhdyc = f32(f32(deby * f32(dbyy0 + f32(dx * par[3]))) + f32(dfby * dbyy0))
        if ideriv > 0:
            dbyx0 = f32(f32(dbyx0 * dx) / par[0])
            dbyy0 = f32(f32(dbyy0 * dy) / par[1])
            dfby = f32(dfby + deby)
            term[0] = f32(dfby * dbyx0)
            term[1] = f32(dfby * dbyy0)
            term[2] = f32(e - f)
            term[3] = f32(f32(-deby * xy) / f32(f32(0.5) - abs(par[3])))
        return profile, dhdxc, dhdyc
    if npt < 0:
        return profile, dhdxc, dhdyc
    x = np.empty(4, dtype=np.float32)
    p1xsq = np.empty(4, dtype=np.float32)
    for ix in range(npt):
        x[ix] = f32(dx + d[ix, npt - 1])
        p1xsq[ix] = f32(x[ix] / p1sq)
    for iy in range(npt):
        y = f32(dy + d[iy, npt - 1])
        p2ysq = f32(y / p2sq)
        for ix in range(npt):
            wt = f32(w[iy, npt - 1] * w[ix, npt - 1])
            xy = f32(x[ix] * y)
            rsq = f32(f32(p1xsq[ix] * x[ix]) + f32(p2ysq * y))
            f = f32(f32(1.0) / f32(f32(1.0) + rsq))
            rsq = f32(rsq + f32(xy * par[3]))
            if rsq < f32(34.0):
                e = f32(math.exp(np.float64(f32(f32(-0.6931472) * rsq))))
                func = f32(f32(par[2] * e) + f32(onemp3 * f))
                deby = f32(f32(f32(f32(0.6931472) * wt) * par[2]) * e)
            else:
                e = f32(0.0)
                func = f32(onemp3 * f)
                deby = f32(0.0)
            profile = f32(profile + f32(wt * func))
            dfby = f32(f32(wt * onemp3) * f32(f * f))
            dbyx0 = f32(f32(2.0) * p1xsq[ix])
            dbyy0 = f32(f32(2.0) * p2ysq)
            dhdxc = f32(f32(dhdxc + f32(deby * f32(dbyx0 + f32(dy * par[3]))))
                        + f32(dfby * dbyx0))
            dhdyc = f32(f32(dhdyc + f32(deby * f32(dbyy0 + f32(dx * par[3]))))
                        + f32(dfby * dbyy0))
            if ideriv > 0:
                dbyx0 = f32(f32(dbyx0 * dx) / par[0])
                dbyy0 = f32(f32(dbyy0 * dy) / par[1])
                term[0] = f32(term[0] + f32(f32(dfby + deby) * dbyx0))
                term[1] = f32(term[1] + f32(f32(dfby + deby) * dbyy0))
                term[2] = f32(term[2] + f32(wt * f32(e - f)))
                term[3] = f32(term[3] - f32(deby * xy))
    return profile, dhdxc, dhdyc


@jit
def _penny2(dx, dy, par, term, ideriv):
    d, w = _D, _W
    profile = f32(0.0)
    dhdxc = f32(0.0)
    dhdyc = f32(0.0)
    p1sq = f32(par[0] * par[0])
    p2sq = f32(par[1] * par[1])
    onemp3 = f32(f32(1.0) - par[2])
    xy = f32(dx * dy)
    if ideriv > 0:
        for k in range(5):
            term[k] = f32(0.0)
    rsq = f32(f32(f32(dx * dx) / p1sq) + f32(f32(dy * dy) / p2sq))
    dfby = f32(rsq + f32(par[4] * xy))
    if dfby > f32(1.0e10):
        return profile, dhdxc, dhdyc
    f = f32(f32(1.0) / f32(f32(1.0) + dfby))
    deby = f32(rsq + f32(par[3] * xy))
    if deby < f32(34.0):
        e = f32(math.exp(np.float64(f32(f32(-0.6931472) * deby))))
    else:
        e = f32(0.0)
    func = f32(f32(par[2] * e) + f32(onemp3 * f))
    npt = _npt(func)
    if npt == 0:
        profile = func
        dfby = f32(onemp3 * f32(f * f))
        deby = f32(f32(f32(0.6931472) * par[2]) * e)
        dbyx0 = f32(f32(f32(2.0) * dx) / p1sq)
        dbyy0 = f32(f32(f32(2.0) * dy) / p2sq)
        dhdxc = f32(f32(deby * f32(dbyx0 + f32(dy * par[3])))
                    + f32(dfby * f32(dbyx0 + f32(dy * par[4]))))
        dhdyc = f32(f32(deby * f32(dbyy0 + f32(dx * par[3])))
                    + f32(dfby * f32(dbyy0 + f32(dx * par[4]))))
        if ideriv > 0:
            dbyx0 = f32(f32(dbyx0 * dx) / par[0])
            dbyy0 = f32(f32(dbyy0 * dy) / par[1])
            term[4] = f32(-dfby * xy)
            dfby = f32(dfby + deby)
            term[0] = f32(dfby * dbyx0)
            term[1] = f32(dfby * dbyy0)
            term[2] = f32(e - f)
            term[3] = f32(-deby * xy)
        return profile, dhdxc, dhdyc
    if npt < 0:
        return profile, dhdxc, dhdyc
    x = np.empty(4, dtype=np.float32)
    p1xsq = np.empty(4, dtype=np.float32)
    for ix in range(npt):
        x[ix] = f32(dx + d[ix, npt - 1])
        p1xsq[ix] = f32(x[ix] / p1sq)
    for iy in range(npt):
        y = f32(dy + d[iy, npt - 1])
        p2ysq = f32(y / p2sq)
        for ix in range(npt):
            wt = f32(w[iy, npt - 1] * w[ix, npt - 1])
            xy = f32(x[ix] * y)
            rsq = f32(f32(p1xsq[ix] * x[ix]) + f32(p2ysq * y))
            f = f32(f32(1.0) / f32(f32(f32(1.0) + rsq) + f32(par[4] * xy)))
            deby = f32(rsq + f32(par[3] * xy))
            if deby < f32(34.0):
                e = f32(math.exp(np.float64(f32(f32(-0.6931472) * deby))))
                func = f32(f32(par[2] * e) + f32(onemp3 * f))
                deby = f32(f32(f32(f32(0.6931472) * wt) * par[2]) * e)
            else:
                e = f32(0.0)
                func = f32(onemp3 * f)
                deby = f32(0.0)
            profile = f32(profile + f32(wt * func))
            dfby = f32(f32(wt * onemp3) * f32(f * f))
            dbyx0 = f32(f32(2.0) * p1xsq[ix])
            dbyy0 = f32(f32(2.0) * p2ysq)
            dhdxc = f32(f32(dhdxc + f32(deby * f32(dbyx0 + f32(dy * par[3]))))
                        + f32(dfby * f32(dbyx0 + f32(dy * par[4]))))
            dhdyc = f32(f32(dhdyc + f32(deby * f32(dbyy0 + f32(dx * par[3]))))
                        + f32(dfby * f32(dbyy0 + f32(dx * par[4]))))
            if ideriv > 0:
                dbyx0 = f32(f32(dbyx0 * dx) / par[0])
                dbyy0 = f32(f32(dbyy0 * dy) / par[1])
                term[0] = f32(term[0] + f32(f32(dfby + deby) * dbyx0))
                term[1] = f32(term[1] + f32(f32(dfby + deby) * dbyy0))
                term[2] = f32(term[2] + f32(wt * f32(e - f)))
                term[3] = f32(term[3] - f32(deby * xy))
                term[4] = f32(term[4] - f32(dfby * xy))
    return profile, dhdxc, dhdyc


@jit
def _lorentz(dx, dy, par, term, ideriv):
    d, w = _D, _W
    profile = f32(0.0)
    dhdxc = f32(0.0)
    dhdyc = f32(0.0)
    p1sq = f32(par[0] * par[0])
    p2sq = f32(par[1] * par[1])
    xy = f32(dx * dy)
    if ideriv > 0:
        for k in range(3):
            term[k] = f32(0.0)
    denom = f32(f32(f32(f32(1.0) + f32(f32(dx * dx) / p1sq)) + f32(f32(dy * dy) / p2sq))
                + f32(xy * par[2]))
    if denom > f32(1.0e10):
        return profile, dhdxc, dhdyc
    func = f32(f32(1.0) / denom)
    npt = _npt(func)
    if npt == 0:
        profile = func
        wfsq = f32(func * func)
        dhdxc = f32(wfsq * f32(f32(f32(f32(2.0) * dx) / p1sq) + f32(dy * par[2])))
        dhdyc = f32(wfsq * f32(f32(f32(f32(2.0) * dy) / p2sq) + f32(dx * par[2])))
        if ideriv > 0:
            term[0] = f32(f32(wfsq * f32(f32(f32(2.0) * f32(dx * dx)) / p1sq)) / par[0])
            term[1] = f32(f32(wfsq * f32(f32(f32(2.0) * f32(dy * dy)) / p2sq)) / par[1])
            term[2] = f32(-wfsq * xy)
        return profile, dhdxc, dhdyc
    if npt < 0:
        return profile, dhdxc, dhdyc
    x = np.empty(4, dtype=np.float32)
    p1xsq = np.empty(4, dtype=np.float32)
    for ix in range(npt):
        x[ix] = f32(dx + d[ix, npt - 1])
        p1xsq[ix] = f32(f32(x[ix] * x[ix]) / p1sq)
    for iy in range(npt):
        y = f32(dy + d[iy, npt - 1])
        p2ysq = f32(f32(y * y) / p2sq)
        for ix in range(npt):
            wt = f32(w[iy, npt - 1] * w[ix, npt - 1])
            xy = f32(x[ix] * y)
            denom = f32(f32(f32(f32(1.0) + p1xsq[ix]) + p2ysq) + f32(xy * par[2]))
            func = f32(f32(1.0) / denom)
            wf = f32(wt * func)
            wfsq = f32(wf * func)
            profile = f32(profile + wf)
            dhdxc = f32(dhdxc + f32(wfsq * f32(f32(f32(f32(2.0) * x[ix]) / p1sq)
                                                + f32(y * par[2]))))
            dhdyc = f32(dhdyc + f32(wfsq * f32(f32(f32(f32(2.0) * y) / p2sq)
                                                + f32(x[ix] * par[2]))))
            if ideriv > 0:
                term[0] = f32(term[0] + f32(f32(wfsq * f32(f32(2.0) * p1xsq[ix])) / par[0]))
                term[1] = f32(term[1] + f32(f32(wfsq * f32(f32(2.0) * p2ysq)) / par[1]))
                term[2] = f32(term[2] - f32(wfsq * xy))
    return profile, dhdxc, dhdyc


@jit
def dp_profile(ipstyp, dx, dy, par, term, ideriv):
    """dp_profile: the analytic function integrated over the pixel at (dx, dy) from its
    centre, with its derivatives by the centre (returned) and, with ideriv > 0, by each
    parameter (into `term`). Returns (profile, dhdxc, dhdyc); NaN for an unknown type
    (IRAF's INDEFR)."""
    dx = f32(dx)
    dy = f32(dy)
    if ipstyp == FCTN_GAUSS:
        p1p2 = f32(par[0] * par[1])
        erfx, dhdxc, dhdsx = daoerf(dx, f32(0.0), par[0])
        erfy, dhdyc, dhdsy = daoerf(dy, f32(0.0), par[1])
        profile = f32(f32(erfx * erfy) / p1p2)
        dhdxc = f32(f32(dhdxc * erfy) / p1p2)
        dhdyc = f32(f32(dhdyc * erfx) / p1p2)
        if ideriv > 0:
            term[0] = f32(f32(f32(dhdsx - f32(erfx / par[0])) * erfy) / p1p2)
            term[1] = f32(f32(f32(dhdsy - f32(erfy / par[1])) * erfx) / p1p2)
        return profile, dhdxc, dhdyc
    if ipstyp == FCTN_MOFFAT25:
        return _moffat(f32(0.3195079), f32(1.0e4), dx, dy, par, term, ideriv)
    if ipstyp == FCTN_PENNY1:
        return _penny1(dx, dy, par, term, ideriv)
    if ipstyp == FCTN_PENNY2:
        return _penny2(dx, dy, par, term, ideriv)
    if ipstyp == FCTN_MOFFAT15:
        return _moffat(f32(0.5874011), f32(5.0e6), dx, dy, par, term, ideriv)
    if ipstyp == FCTN_LORENTZ:
        return _lorentz(dx, dy, par, term, ideriv)
    return f32(np.nan), f32(0.0), f32(0.0)


@jit
def _cubic(f1, f2, f3, f4, t):
    """One of bicubic's four-point interpolations: value and derivative at t."""
    c1 = f32(f32(0.5) * f32(f3 - f1))
    c4 = f32(f32(f3 - f2) - c1)
    c2 = f32(f32(f32(f32(3.0) * c4) - f32(f32(0.5) * f32(f4 - f2))) + c1)
    c3 = f32(c4 - c2)
    c4 = f32(t * c3)
    value = f32(f32(t * f32(f32(t * f32(c4 + c2)) + c1)) + f2)
    deriv = f32(f32(t * f32(f32(c4 * f32(3.0)) + f32(f32(2.0) * c2))) + c1)
    return value, deriv, c1, c2, c3


@jit
def bicubic(psf, k, x0, y0, dx, dy):
    """bicubic on the 4x4 box of table k whose (1,1) element is psf[k, y0, x0] (0-based):
    the value between its second and third columns and rows, and its derivatives."""
    temp = np.empty(4, dtype=np.float32)
    dfdxt = np.empty(4, dtype=np.float32)
    for jy in range(4):
        row = psf[k, y0 + jy]
        temp[jy], dfdxt[jy], _, _, _ = _cubic(row[x0], row[x0 + 1], row[x0 + 2], row[x0 + 3],
                                              dx)
    interp, dfdy, _, _, _ = _cubic(temp[0], temp[1], temp[2], temp[3], dy)
    c1 = f32(f32(0.5) * f32(dfdxt[2] - dfdxt[0]))
    c4 = f32(f32(dfdxt[2] - dfdxt[1]) - c1)
    c2 = f32(f32(f32(f32(3.0) * c4) - f32(f32(0.5) * f32(dfdxt[3] - dfdxt[1]))) + c1)
    c3 = f32(c4 - c2)
    dfdx = f32(f32(dy * f32(f32(dy * f32(f32(dy * c3) + c2)) + c1)) + dfdxt[1])
    return interp, dfdx, dfdy


@jit
def i_nint(x):
    """f2c's i_nint: the nearest whole number, halves away from zero."""
    v = np.float64(x)
    return int(math.floor(v + 0.5)) if v >= 0 else -int(math.floor(0.5 - v))


@jit
def dp_usepsf(ipstyp, dx, dy, bright, par, psf, npsf, nexp, nfrac, deltax, deltay):
    """dp_usepsf: the PSF scaled by `bright` at (dx, dy) from its centre, and its
    derivatives by the centre: (value, dvdxc, dvdyc). psf[k, y, x] holds the
    nexp + nfrac look-up tables of side npsf; deltax, deltay are the star's place on
    the frame as the variability terms take it."""
    junk = np.zeros(MAX_NEXPTERMS, dtype=np.float32)
    nterm = nexp + nfrac
    prof, dvdxc, dvdyc = dp_profile(ipstyp, dx, dy, par, junk, 0)
    psfval = f32(bright * prof)
    dvdxc = f32(bright * dvdxc)
    dvdyc = f32(bright * dvdyc)
    if nterm <= 0:
        return psfval, dvdxc, dvdyc
    if nexp == 1:
        junk[0] = f32(1.0)
    elif nexp == 3:
        junk[0] = f32(1.0)
        junk[1] = deltax
        junk[2] = deltay
    elif nexp == 6:
        junk[0] = f32(1.0)
        junk[1] = deltax
        junk[2] = deltay
        junk[3] = f32(f32(f32(1.5) * f32(deltax * deltax)) - f32(0.5))
        junk[4] = f32(deltax * deltay)
        junk[5] = f32(f32(f32(1.5) * f32(deltay * deltay)) - f32(0.5))
    if nfrac > 0:
        j = nexp
        junk[j] = f32(f32(-2.0) * f32(dx - f32(i_nint(dx))))
        j += 1
        junk[j] = f32(f32(-2.0) * f32(dy - f32(i_nint(dy))))
        j += 1
        junk[j] = f32(f32(f32(1.5) * f32(junk[j - 2] * junk[j - 2])) - f32(0.5))
        j += 1
        junk[j] = f32(junk[j - 3] * junk[j - 2])
        j += 1
        junk[j] = f32(f32(f32(1.5) * f32(junk[j - 3] * junk[j - 3])) - f32(0.5))
    middle = f32((npsf + 1) // 2)
    xx = f32(f32(f32(2.0) * dx) + middle)
    lx = int(xx)
    yy = f32(f32(f32(2.0) * dy) + middle)
    ly = int(yy)
    for k in range(nterm):
        # psf[lx-1, ly-1] 1-based is the box's first element: 0-based lx-2, ly-2.
        corr, dfdx, dfdy = bicubic(psf, k, lx - 2, ly - 2, f32(xx - f32(lx)),
                                   f32(yy - f32(ly)))
        psfval = f32(psfval + f32(junk[k] * corr))
        dvdxc = f32(dvdxc - f32(junk[k] * dfdx))
        dvdyc = f32(dvdyc - f32(junk[k] * dfdy))
    return psfval, dvdxc, dvdyc
