"""images.immatch's geomap without the task: the coordinate transformation from a
reference to an input frame, fitted to a list of matched positions --
immatch/src/geometry/t_geomap.gx and images/lib/geofit.gx (geo_fit, geo_fxy,
geo_ftheta, geo_fmagnify, geo_flinear, geo_mreject), with geo_lcoeff and
geo_gcoeff for the shift, scale and rotation reported.

The fit is in real by default (calctype = real) and in double with calctype =
double, as IRAF's: the positions, surfaces and residuals in that precision, the
sums of the constrained geometries and the rms in double. With real, every
operation on reals is rounded to single precision, as IRAF's code rounds it.

What follows from the code, kept:

* a general fit is a linear surface (a plane, xorder = yorder = 2 without cross
  terms) plus, when the orders ask for more, a second surface fitted to what the
  plane leaves; the database keeps both, surface1 and surface2;
* shift and xyscale are fitted as surfaces of order 1 and are then written back
  as planes; rotate, rscale and rxyscale are solved in closed form from weighted
  sums about the means;
* rejection counts the points of zero weight from the weights given, not from
  the weights it has just set, as IRAF's geo_mreject does;
* the results file prints the mean input position with IRAF's misspelt format,
  "%g0.7".

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import gsurfit, iraffmt
from .apphot_text import fprintf
from .scombine import fp_equalr

f32 = np.float32
GEOMETRIES = ("shift", "xyscale", "rotate", "rscale", "rxyscale", "general")
FUNCTIONS = ("chebyshev", "legendre", "polynomial")
XTERMS = ("none", "half", "full")
SHIFT, XYSCALE, ROTATE, RSCALE, RXYSCALE, GENERAL = range(1, 7)
GS_XTERMS = {"none": gsurfit.XNONE, "half": gsurfit.XHALF, "full": gsurfit.XFULL}
MAX_REAL = f32(3.402823e38)
EPSILOND = 2.2204460492503131e-16
# math.h's constants have no "d": SPP makes them real, and the double arithmetic
# that uses them gets their single-precision value.
TWOPI = float(f32(6.2831853071795864769))
RADIAN = float(f32(57.295779513082320877))
INDEFR = f32(1.6e38)


class GeomapError(ValueError):
    """What geomap stops a list on, in its words."""


def _fp_normd(x: float) -> tuple[float, int]:
    tol = EPSILOND * 10.0
    absx, expon = abs(x), 0
    if absx > 0:
        while absx < 1.0 - tol:
            absx *= 10.0
            expon -= 1
            if absx == 0.0:
                return 0.0, 0
        while absx >= 10.0 + tol:
            absx /= 10.0
            expon += 1
    return (-absx if x < 0 else absx), expon


def fp_equald(x: float, y: float) -> bool:
    if x == y:
        return True
    if x == 0.0 or y == 0.0:
        return False
    nx, ex = _fp_normd(x)
    ny, ey = _fp_normd(y)
    if ex != ey:
        return False
    return 1.0 + abs(nx - ny) <= 1.0 + EPSILOND * 32.0


@dataclass
class Fit:
    """geomap's fit structure (GM_*)."""

    geometry: int = GENERAL
    function: str = "polynomial"
    xxorder: int = 2
    xyorder: int = 2
    xxterms: str = "half"
    yxorder: int = 2
    yyorder: int = 2
    yxterms: str = "half"
    maxiter: int = 0
    reject: float | None = 3.0
    real: bool = True
    record: str = ""
    xoref: float = 0.0
    yoref: float = 0.0
    xoin: float = 0.0
    yoin: float = 0.0
    xmin: float = 0.0
    xmax: float = 0.0
    ymin: float = 0.0
    ymax: float = 0.0
    npts: int = 0
    nwts0: int = 0
    xrms: float = 0.0
    yrms: float = 0.0
    nreject: int = 0
    rejected: list[int] = field(default_factory=list)
    sx1: gsurfit.Surface | None = None
    sy1: gsurfit.Surface | None = None
    sx2: gsurfit.Surface | None = None
    sy2: gsurfit.Surface | None = None
    xmsg: str = ""
    ymsg: str = ""
    projection: int = 0          # GM_PROJECTION: ccmap's sky projection, 0 for none
    xo: float | None = None      # GM_XO, GM_YO: a point the linear surfaces of a
    yo: float | None = None      # general fit pass through (ccmap's reference pixel)

    def axis(self, xfit: bool) -> str:
        """The axis in geo_fit's messages: X and Y, or XI and ETA with a projection."""
        if self.projection:
            return "XI" if xfit else "ETA"
        return "X" if xfit else "Y"

    @property
    def t(self):
        return f32 if self.real else np.float64

    @property
    def kind(self) -> int:
        return gsurfit.NAMES[self.function]


# --------------------------------------------------------------- reading


def _garg(word: str):
    value = iraffmt.ctod(word)
    if value is None:
        raise ValueError(word)
    return value


def read_xy(text: str, xmin=None, xmax=None, ymin=None, ymax=None, real=True):
    """geo_rdxy: xref, yref, xin, yin of the lines with four numbers, in range."""
    t = f32 if real else np.float64
    rows = []
    for line in text.splitlines():
        values = []
        for word in line.split()[:4]:
            try:
                values.append(t(_garg(word)))
            except ValueError:
                break
        if len(values) < 4:
            continue
        xr, yr = values[0], values[1]
        if xmin is not None and xr < t(xmin):
            continue
        if xmax is not None and xr > t(xmax):
            continue
        if ymin is not None and yr < t(ymin):
            continue
        if ymax is not None and yr > t(ymax):
            continue
        rows.append(values)
    a = np.array(rows, dtype=t).reshape(-1, 4)
    return a[:, 0].copy(), a[:, 1].copy(), a[:, 2].copy(), a[:, 3].copy()


def _asum(a, t):
    total = t(0.0)
    for v in a:
        total = t(total + v)
    return total


# ------------------------------------------------------------------ fits


def _range(fit: Fit):
    t = fit.t
    if fp_equald(fit.xmin, fit.xmax):
        xmin, xmax = t(fit.xmin - 0.5), t(fit.xmax + 0.5)
    else:
        xmin, xmax = t(fit.xmin), t(fit.xmax)
    if fp_equald(fit.ymin, fit.ymax):
        ymin, ymax = t(fit.ymin - 0.5), t(fit.ymax + 0.5)
    else:
        ymin, ymax = t(fit.ymin), t(fit.ymax)
    return xmin, xmax, ymin, ymax


def _plane(fit: Fit, c0, c1, c2, rng) -> gsurfit.Surface:
    """gsinit of a plane, gssave, the three coefficients put in, gsrestore."""
    xmin, xmax, ymin, ymax = rng
    sf = gsurfit.init(fit.kind, 2, 2, gsurfit.XNONE, xmin, xmax, ymin, ymax, real=fit.real)
    saved = gsurfit.save(sf)
    t = fit.t
    return gsurfit.restore(saved[:8] + [t(c0), t(c1), t(c2)], real=fit.real)


def _status(ier, axis):
    if ier == gsurfit.NO_DEG_FREEDOM:
        raise GeomapError(f"Too few data points for {axis} fit.")
    if ier == gsurfit.SINGULAR:
        return f"Warning singular {axis} fit."
    return f"{axis} fit ok."


def _count0(w) -> int:
    return int(sum(1 for v in w if v <= 0.0))


def _sumsq(w, resid) -> float:
    total = 0.0
    for a, r in zip(w, resid, strict=True):
        total = total + float(a * (r * r))
    return total


def fxy(fit: Fit, x, y, z, w, xfit: bool):
    """geo_fxy: one coordinate's surfaces and residuals."""
    t = fit.t
    rng = _range(fit)
    xmin, xmax, ymin, ymax = rng
    axis = fit.axis(xfit)
    xorder, yorder, xterms = ((fit.xxorder, fit.xyorder, fit.xxterms) if xfit
                              else (fit.yxorder, fit.yyorder, fit.yxterms))
    sf2 = None
    if fit.geometry == SHIFT:
        sf = gsurfit.init(fit.kind, 1, 1, gsurfit.XNONE, xmin, xmax, ymin, ymax,
                          real=fit.real)
        zfit = (z - (x if xfit else y)).astype(t)
        ier = gsurfit.fit(sf, x, y, zfit, w)
        c = sf.coeff[0]
        if fit.kind == gsurfit.POLYNOMIAL:
            coeffs = (c, 1.0, 0.0) if xfit else (c, 0.0, 1.0)
        elif xfit:
            coeffs = (t(c + t(t(xmax + xmin) / t(2.0))), t(t(xmax - xmin) / t(2.0)), 0.0)
        else:
            coeffs = (t(c + t(t(ymin + ymax) / t(2.0))), 0.0, t(t(ymax - ymin) / t(2.0)))
        sf1 = _plane(fit, *coeffs, rng)
    elif fit.geometry == XYSCALE:
        sf1 = gsurfit.init(fit.kind, 2 if xfit else 1, 1 if xfit else 2, gsurfit.XNONE,
                           xmin, xmax, ymin, ymax, real=fit.real)
        ier = gsurfit.fit(sf1, x, y, z, w)
    else:
        sf1 = gsurfit.init(fit.kind, 2, 2, gsurfit.XNONE, xmin, xmax, ymin, ymax,
                           real=fit.real)
        if fit.xo is not None and fit.yo is not None:
            # GM_ZO: the mean (GM_XOREF, GM_YOREF), which ccmap sets to 0
            sf1.xref, sf1.yref = t(fit.xo), t(fit.yo)
            sf1.zref = t(fit.xoref if xfit else fit.yoref)
        ier = gsurfit.fit(sf1, x, y, z, w)
        if xorder > 2 or yorder > 2 or GS_XTERMS[xterms] == gsurfit.XFULL:
            sf2 = gsurfit.init(fit.kind, xorder, yorder, GS_XTERMS[xterms], xmin, xmax,
                               ymin, ymax, real=fit.real)
    msg = _status(ier, axis)
    resid = (z - gsurfit.vector(sf1, x, y)).astype(t)
    if sf2 is not None:
        ier = gsurfit.fit(sf2, x, y, resid, w)
        msg = _status(ier, axis)
        resid = (resid - gsurfit.vector(sf2, x, y)).astype(t)
    fit.nwts0 = _count0(w)
    if xfit:
        fit.xrms = _sumsq(w, resid)
        fit.sx1, fit.sx2, fit.xmsg = sf1, sf2, msg
    else:
        fit.yrms = _sumsq(w, resid)
        fit.sy1, fit.sy2, fit.ymsg = sf1, sf2, msg
    fit.npts = len(x)
    return resid


def _sums(fit, xref, yref, xin, yin, w, minimum=2):
    sw = sxr = syr = sxi = syi = 0.0
    for i in range(len(xref)):
        sw = sw + float(w[i])
        sxr = sxr + float(w[i] * xref[i])
        syr = syr + float(w[i] * yref[i])
        sxi = sxi + float(w[i] * xin[i])
        syi = syi + float(w[i] * yin[i])
    if sw < minimum:
        msg = f"Too few data points for {fit.axis(True)} and {fit.axis(False)} fits."
        fit.xmsg = fit.ymsg = msg
        raise GeomapError(msg)
    xr0, yr0, xi0, yi0 = sxr / sw, syr / sw, sxi / sw, syi / sw
    s = dict(sxrxr=0.0, syryr=0.0, syrxi=0.0, sxryi=0.0, sxrxi=0.0, syryi=0.0)
    for i in range(len(xref)):
        dxr = float(xref[i]) - xr0
        dyr = float(yref[i]) - yr0
        dxi = float(xin[i]) - xi0
        dyi = float(yin[i]) - yi0
        wi = float(w[i])
        s["sxrxr"] = s["sxrxr"] + wi * dxr * dxr
        s["syryr"] = s["syryr"] + wi * dyr * dyr
        s["syrxi"] = s["syrxi"] + wi * dyr * dxi
        s["sxryi"] = s["sxryi"] + wi * dxr * dyi
        s["sxrxi"] = s["sxrxi"] + wi * dxr * dxi
        s["syryi"] = s["syryi"] + wi * dyr * dyi
    return (xr0, yr0, xi0, yi0), s


def _theta(s):
    """The rotation of geo_ftheta and geo_fmagnify, and the sign of the
    determinant (a flip)."""
    num = s["sxrxi"] * s["syryi"]
    denom = s["syrxi"] * s["sxryi"]
    det = 0.0 if fp_equald(num, denom) else num - denom
    if det < 0.0:
        num = s["syrxi"] + s["sxryi"]
        denom = -s["sxrxi"] + s["syryi"]
    else:
        num = s["syrxi"] - s["sxryi"]
        denom = s["sxrxi"] + s["syryi"]
    if fp_equald(num, 0.0) and fp_equald(denom, 0.0):
        theta, ok = 0.0, False
    else:
        theta = math.atan2(num, denom)
        if theta < 0.0:
            theta = theta + TWOPI
        ok = True
    return theta, det, num, denom, ok


def _closed(fit, means, cthetax, sthetax, cthetay, sthetay, xref, yref, xin, yin, w):
    """The two planes of a closed-form geometry, their residuals and rms."""
    t = fit.t
    rng = _range(fit)
    xmin, xmax, ymin, ymax = rng
    xr0, yr0, xi0, yi0 = means
    if fit.kind == gsurfit.POLYNOMIAL:
        cx = (xi0 - (xr0 * cthetax + yr0 * sthetax), cthetax, sthetax)
        cy = (yi0 - (-xr0 * sthetay + yr0 * cthetay), -sthetay, cthetay)
    else:
        sxp, sxm = float(t(xmax + xmin)), float(t(xmax - xmin))
        syp, sym = float(t(ymax + ymin)), float(t(ymax - ymin))
        cx = (xi0 - (xr0 * cthetax + yr0 * sthetax) + cthetax * sxp / 2.0
              + sthetax * syp / 2, cthetax * sxm / 2.0, sthetax * sym / 2.0)
        cy = (yi0 - (-xr0 * sthetay + yr0 * cthetay) - sthetay * sxp / 2.0
              + cthetay * syp / 2.0, -sthetay * sxm / 2.0, cthetay * sym / 2.0)
    fit.sx1 = _plane(fit, *cx, rng)
    fit.sy1 = _plane(fit, *cy, rng)
    fit.sx2 = fit.sy2 = None
    xresid = (xin - gsurfit.vector(fit.sx1, xref, yref)).astype(t)
    yresid = (yin - gsurfit.vector(fit.sy1, xref, yref)).astype(t)
    fit.nwts0 = _count0(w)
    fit.xrms = _sumsq(w, xresid)
    fit.yrms = _sumsq(w, yresid)
    fit.npts = len(xref)
    return xresid, yresid


def _ok(fit, ok):
    x, y = fit.axis(True), fit.axis(False)
    fit.xmsg, fit.ymsg = ((f"{x} fit ok.", f"{y} fit ok.") if ok
                          else (f"Warning singular {x} fit.", f"Warning singular {y} fit."))


def ftheta(fit, xref, yref, xin, yin, w):
    """geo_ftheta: rotation and shift."""
    means, s = _sums(fit, xref, yref, xin, yin, w)
    theta, det, _, _, ok = _theta(s)
    _ok(fit, ok)
    ctheta, stheta = math.cos(theta), math.sin(theta)
    cthetax, sthetay = (-ctheta, -stheta) if det < 0.0 else (ctheta, stheta)
    return _closed(fit, means, cthetax, stheta, ctheta, sthetay, xref, yref, xin, yin, w)


def fmagnify(fit, xref, yref, xin, yin, w):
    """geo_fmagnify: rotation, one scale and shift."""
    means, s = _sums(fit, xref, yref, xin, yin, w)
    theta, det, num, denom, ok = _theta(s)
    _ok(fit, ok)
    ctheta, stheta = math.cos(theta), math.sin(theta)
    num = denom * ctheta + num * stheta
    denom = s["sxrxr"] + s["syryr"]
    if denom <= 0.0:
        mag = 1.0
        _ok(fit, False)
    else:
        mag = num / denom
        _ok(fit, True)
    if det < 0.0:
        cthetax, sthetay = -mag * ctheta, -mag * stheta
    else:
        cthetax, sthetay = mag * ctheta, mag * stheta
    return _closed(fit, means, cthetax, mag * stheta, mag * ctheta, sthetay,
                   xref, yref, xin, yin, w)


def flinear(fit, xref, yref, xin, yin, w):
    """geo_flinear: rotation, two scales and shift."""
    means, s = _sums(fit, xref, yref, xin, yin, w, 3)
    num = 2.0 * (s["sxrxr"] * s["syrxi"] * s["syryi"] - s["syryr"] * s["sxrxi"] * s["sxryi"])
    denom = (s["syryr"] * (s["sxrxi"] - s["sxryi"]) * (s["sxrxi"] + s["sxryi"])
             - s["sxrxr"] * (s["syrxi"] + s["syryi"]) * (s["syrxi"] - s["syryi"]))
    if fp_equald(num, 0.0) and fp_equald(denom, 0.0):
        theta = 0.0
        _ok(fit, False)
    else:
        theta = math.atan2(num, denom) / 2.0
        if theta < 0.0:
            theta = theta + TWOPI
        _ok(fit, True)
    ctheta, stheta = math.cos(theta), math.sin(theta)
    num = s["sxrxi"] * ctheta - s["sxryi"] * stheta
    if s["sxrxr"] <= 0.0:
        xmag = 1.0
        _ok(fit, False)
    else:
        xmag = num / s["sxrxr"]
        _ok(fit, True)
    num = s["syrxi"] * stheta + s["syryi"] * ctheta
    if s["syryr"] <= 0.0:
        ymag = 1.0
        _ok(fit, False)
    else:
        ymag = num / s["syryr"]
        _ok(fit, True)
    return _closed(fit, means, xmag * ctheta, ymag * stheta, ymag * ctheta, xmag * stheta,
                   xref, yref, xin, yin, w)


def _one_pass(fit, xref, yref, xin, yin, w):
    if fit.geometry == ROTATE:
        return ftheta(fit, xref, yref, xin, yin, w)
    if fit.geometry == RSCALE:
        return fmagnify(fit, xref, yref, xin, yin, w)
    if fit.geometry == RXYSCALE:
        return flinear(fit, xref, yref, xin, yin, w)
    xresid = fxy(fit, xref, yref, xin, w, True)
    yresid = fxy(fit, xref, yref, yin, w, False)
    return xresid, yresid


def mreject(fit, xref, yref, xin, yin, w, xresid, yresid):
    """geo_mreject: points beyond reject sigma in x or y dropped, the fit made
    again, up to maxiter times."""
    t = fit.t
    twts = np.array(w, dtype=t)
    fit.rejected = []
    nreject = 0
    niter = 0
    npts = len(xref)
    while True:
        if npts - fit.nwts0 > 1:
            cutx = t(fit.reject * math.sqrt(fit.xrms / (npts - fit.nwts0 - 1)))
            cuty = t(fit.reject * math.sqrt(fit.yrms / (npts - fit.nwts0 - 1)))
        else:
            cutx = cuty = MAX_REAL
        for i in range(npts):
            if twts[i] > 0.0 and (abs(xresid[i]) > cutx or abs(yresid[i]) > cuty):
                twts[i] = t(0.0)
                nreject += 1
                fit.rejected.append(i)
        if nreject - fit.nreject <= 0:
            break
        fit.nreject = nreject
        fit.nwts0 = _count0(w)
        xresid, yresid = _one_pass(fit, xref, yref, xin, yin, twts)
        fit.xrms = _sumsq(twts, xresid)
        fit.yrms = _sumsq(twts, yresid)
        niter += 1
        if niter >= fit.maxiter:
            break
    return xresid, yresid, twts


def fit_list(fit: Fit, xref, yref, xin, yin, w):
    """geo_fit: the geometry's fit, then the rejection. (xresid, yresid,
    weights after rejection)."""
    fit.nreject = 0
    fit.rejected = []
    xresid, yresid = _one_pass(fit, xref, yref, xin, yin, w)
    if fit.maxiter <= 0 or fit.reject is None:
        return xresid, yresid, np.array(w)
    return mreject(fit, xref, yref, xin, yin, w, xresid, yresid)


# ----------------------------------------------------------------- report


def _gcoeff(fit, sx, sy):
    """geo_gcoeff: the shift and the linear terms a, b, c, d in pixels."""
    t = fit.t

    def ranges(sf):
        if sf.type != gsurfit.POLYNOMIAL:
            return (t(t(t(sf.xmax) - t(sf.xmin)) / t(2.0)), t(-t(t(sf.xmax) + t(sf.xmin))
                                                               / t(2.0)),
                    t(t(t(sf.ymax) - t(sf.ymin)) / t(2.0)), t(-t(t(sf.ymax) + t(sf.ymin))
                                                               / t(2.0)))
        return t(1.0), t(0.0), t(1.0), t(0.0)

    xxr, xxm, xyr, xym = ranges(sx)
    yxr, yxm, yyr, yym = ranges(sy)
    def terms(sf):
        # (constant, x term, y term). IRAF reads coeff[1] and coeff[2] as the x and
        # y terms whatever the surface; a surface of one variable (xyscale's) has
        # two coefficients, and IRAF then reads past them -- memory that holds
        # anything, its listing and database disagreeing with each other. Its
        # garbage is multiplied by zero for polynomials, which this reproduces;
        # for chebyshev and legendre harwood gives the shift such a surface has.
        c = sf.coeff
        zero = t(0.0)
        if sf.nxcoeff == 1:
            return c[0], zero, c[1] if len(c) > 1 else zero
        if sf.nycoeff == 1:
            return c[0], c[1], zero
        return c[0], c[1], c[2]

    x0, x1, x2 = terms(sx)
    y0, y1, y2 = terms(sy)
    xshift = t(t(x0 + t(t(x1 * xxm) / xxr)) + t(t(x2 * xym) / xyr))
    yshift = t(t(y0 + t(t(y1 * yxm) / yxr)) + t(t(y2 * yym) / yyr))
    xc, yc = sx.coeff, sy.coeff
    a = t(xc[1] / xxr) if sx.nxcoeff > 1 else t(0.0)
    b = t(xc[sx.nxcoeff] / xyr) if sx.nycoeff > 1 else t(0.0)
    c = t(yc[1] / yxr) if sy.nxcoeff > 1 else t(0.0)
    d = t(yc[sy.nxcoeff] / yyr) if sy.nycoeff > 1 else t(0.0)
    return xshift, yshift, a, b, c, d


def _equal(fit, x, y) -> bool:
    return fp_equalr(x, y) if fit.real else fp_equald(float(x), float(y))


def scale_rotation(fit, a, b, c, d):
    """xscale, yscale, xrot, yrot from the linear terms (geo_lcoeff, geo_show)."""
    t = fit.t
    xscale = t(math.sqrt(t(t(a * a) + t(c * c))))
    yscale = t(math.sqrt(t(t(b * b) + t(d * d))))
    if _equal(fit, a, t(0.0)) and _equal(fit, c, t(0.0)):
        xrot = t(0.0)
    else:
        xrot = t(math.atan2(-c, a) * RADIAN)
    if xrot < 0.0:
        xrot = t(xrot + t(360.0))
    if _equal(fit, b, t(0.0)) and _equal(fit, d, t(0.0)):
        yrot = t(0.0)
    else:
        yrot = t(math.atan2(b, d) * RADIAN)
    if yrot < 0.0:
        yrot = t(yrot + t(360.0))
    return xscale, yscale, xrot, yrot


def _pg(fit, value, fmt="%g"):
    """parg$t of a value of the fit's precision with fmt."""
    if fmt == "%g":
        return iraffmt.g(float(value), double=not fit.real)
    return fprintf(fmt, float(value))


def show(fit: Fit, comment: bool) -> str:
    """geo_show."""
    xshift, yshift, a, b, c, d = _gcoeff(fit, fit.sx1, fit.sy1)
    xscale, yscale, xrot, yrot = scale_rotation(fit, a, b, c, d)
    p = "#     " if comment else "    "

    def g7(v):
        return iraffmt.printf(float(v), "g", 7)

    def f5(v):
        return iraffmt.printf(float(v), "f", 5)

    out = ["# Coordinate mapping parameters\n" if comment
           else "Coordinate mapping parameters\n",
           f"{p}Mean Xref and Yref: {g7(fit.xoref)}  {g7(fit.yoref)}\n"]
    if comment:
        out.append(f"{p}Mean Xin and Yin: {g7(fit.xoin)}  "
                   f"{iraffmt.g(fit.yoin, double=True)}0.7\n")
    else:
        out.append(f"{p}Mean Xin and Yin: {g7(fit.xoin)}  {g7(fit.yoin)}\n")
    out += [f"{p}X and Y shift: {g7(xshift)}  {g7(yshift)}  (xin  yin)\n",
            f"{p}X and Y scale: {g7(xscale)}  {g7(yscale)}  (xin / xref  yin / yref)\n",
            f"{p}X and Y axis rotation: {f5(xrot)}  {f5(yrot)}  (degrees  degrees)\n"]
    return "".join(out)


def rms(fit: Fit) -> tuple[float, float]:
    """The rms geomap prints: sqrt(sum / (ngood - 1)), in double."""
    ngood = fit.npts - fit.nwts0
    if ngood <= 1:
        return 0.0, 0.0
    return math.sqrt(fit.xrms / (ngood - 1)), math.sqrt(fit.yrms / (ngood - 1))


def evaluate(fit: Fit, xref, yref):
    """geo_eval: the fitted input positions."""
    xi = gsurfit.vector(fit.sx1, xref, yref)
    if fit.sx2 is not None:
        xi = (gsurfit.vector(fit.sx2, xref, yref) + xi).astype(fit.t)
    eta = gsurfit.vector(fit.sy1, xref, yref)
    if fit.sy2 is not None:
        eta = (gsurfit.vector(fit.sy2, xref, yref) + eta).astype(fit.t)
    return xi, eta


def listing(fit: Fit, xref, yref, xin, yin, w) -> str:
    """geo_plist."""
    t = fit.t
    xfit, yfit = evaluate(fit, xref, yref)
    twts = np.array(w, dtype=t)
    for i in fit.rejected:
        if w[i] > 0.0:
            twts[i] = t(0.0)
    head = ("\n# Input Coordinate Listing\n#     Column 1: X (reference) \n"
            "#     Column 2: Y (reference)\n#     Column 3: X (input)\n"
            "#     Column 4: Y (input)\n#     Column 5: X (fit)\n#     Column 6: Y (fit)\n"
            "#     Column 7: X (residual)\n#     Column 8: Y (residual)\n\n")
    fmt = "%9.7g" if fit.real else "%16.14g"
    lines = [head]
    for i in range(len(xref)):
        if twts[i] > 0.0:
            cols = (xfit[i], yfit[i], t(xin[i] - xfit[i]), t(yin[i] - yfit[i]))
        else:
            cols = (None, None, None, None)
        v = [xref[i], yref[i], xin[i], yin[i], *cols]
        lines.append(fprintf(f"{fmt} {fmt}  {fmt} {fmt}  {fmt} {fmt}  {fmt} {fmt}\n",
                             *[None if x is None else float(x) for x in v]))
    lines.append("\n")
    return "".join(lines)


def record(fit: Fit) -> str:
    """geo_mout: the database record."""
    t = fit.t
    npts = max(0, fit.npts - fit.nwts0)
    xrms, yrms = t(max(0.0, fit.xrms)), t(max(0.0, fit.yrms))
    if npts > 1:
        xrms = t(math.sqrt(t(xrms / t(npts - 1))))
        yrms = t(math.sqrt(t(yrms / t(npts - 1))))
    else:
        xrms = yrms = t(0.0)
    xshift, yshift, a, b, c, d = _gcoeff(fit, fit.sx1, fit.sy1)
    xscale, yscale, xrot, yrot = scale_rotation(fit, a, b, c, d)

    def gd(v):
        return iraffmt.g(float(v), double=True)

    def gt(v):
        return _pg(fit, v)

    out = [f"# {iraffmt.cnvtime()}\n", f"begin\t{fit.record}\n",
           f"\txrefmean\t{gd(fit.xoref)}\n", f"\tyrefmean\t{gd(fit.yoref)}\n",
           f"\txmean\t\t{gd(fit.xoin)}\n", f"\tymean\t\t{gd(fit.yoin)}\n",
           f"\tgeometry\t{GEOMETRIES[fit.geometry - 1]}\n", f"\tfunction\t{fit.function}\n",
           f"\txshift\t\t{gt(xshift)}\n", f"\tyshift\t\t{gt(yshift)}\n",
           f"\txmag\t\t{gt(xscale)}\n", f"\tymag\t\t{gt(yscale)}\n",
           f"\txrotation\t{gt(xrot)}\n", f"\tyrotation\t{gt(yrot)}\n",
           f"\txrms\t\t{gt(xrms)}\n", f"\tyrms\t\t{gt(yrms)}\n"]
    for name, sx, sy in (("surface1", fit.sx1, fit.sy1), ("surface2", fit.sx2, fit.sy2)):
        xs = gsurfit.save(sx) if sx is not None else []
        ys = gsurfit.save(sy) if sy is not None else []
        n = max(len(xs), len(ys))
        xs += [0.0] * (n - len(xs))
        ys += [0.0] * (n - len(ys))
        out.append(f"\t{name}\t{n}\n")
        out += [f"\t\t\t{gt(t(a))}\t{gt(t(b))}\n" for a, b in zip(xs, ys, strict=True)]
    return "".join(out)


@dataclass
class Result:
    fit: Fit
    xref: np.ndarray
    yref: np.ndarray
    xin: np.ndarray
    yin: np.ndarray
    weights: np.ndarray
    xresid: np.ndarray
    yresid: np.ndarray


def map_list(fit: Fit, text: str, xmin=None, xmax=None, ymin=None, ymax=None) -> Result:
    """geo_map without its output: the list read, the means and limits, the fit.
    Raises GeomapError("... has no data in range") or the fit's error."""
    t = fit.t
    xref, yref, xin, yin = read_xy(text, xmin, xmax, ymin, ymax, fit.real)
    npts = len(xref)
    if npts <= 0:
        raise GeomapError("no data in range")
    fit.xoref = float(t(_asum(xref, t) / t(npts)))
    fit.yoref = float(t(_asum(yref, t) / t(npts)))
    fit.xoin = float(t(_asum(xin, t) / t(npts)))
    fit.yoin = float(t(_asum(yin, t) / t(npts)))
    w = np.ones(npts, dtype=t)
    fit.xmin = float(t(xmin)) if xmin is not None else float(xref.min())
    fit.xmax = float(t(xmax)) if xmax is not None else float(xref.max())
    fit.ymin = float(t(ymin)) if ymin is not None else float(yref.min())
    fit.ymax = float(t(ymax)) if ymax is not None else float(yref.max())
    fit.sx1 = fit.sy1 = fit.sx2 = fit.sy2 = None
    try:
        xresid, yresid, _ = fit_list(fit, xref, yref, xin, yin, w)
    except GeomapError:
        raise GeomapError("Too few points for X or Y fits.") from None
    return Result(fit, xref, yref, xin, yin, w, xresid, yresid)


def read_path(path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")
