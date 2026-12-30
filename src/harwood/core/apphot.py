"""IRAF's apphot arithmetic: centring, sky fitting and aperture sums.

`center`, `fitsky` and `phot` in IRAF are one pipeline with three entry
points: phot centres the star (centerpars), fits the sky around the *new*
centre (fitskypars), then sums the apertures and computes magnitudes
(photpars). This module is that pipeline, ported from iraf-community 2.18
(`noao/digiphot/apphot/{center,fitsky,phot,aputil}`), so a magnitude from
harwood is the magnitude IRAF would have printed for the same star -- and a
test holds it to IRAF's own output.

What is ported, and what is not yet:

=============  ========================================================
centring       centroid (IRAF's default), gauss, ofilter and none, with
               the symmetry clean; gauss through IRAF's own nlfit.
sky            every algorithm (core/fitsky.py): centroid (the default),
               mode, median, mean, gauss, ofilter, crosscor and
               constant, with k-sigma rejection, region growing,
               percentile clips and histogram smoothing. Not the
               interactive histplot and radplot, nor file.
apertures      the sums with IRAF's fractional edge pixels, the
               three-term error, the itime correction; absorption
               features too (datapars emission = no).
=============  ========================================================

Positions are 1-based (x, y) image coordinates, as in IRAF.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import nlfit

f32 = np.float32
CONVERT = 0.424660900          # FWHM to sigma, as apfitcen.x has it
SQRTOFPI = 1.7724538509055160273

# IRAF's error codes, as phot writes them in the CIER, SIER and PIER columns.
# From noao/digiphot/apphot/lib/{center,fitsky,phot}.h.
CTR_OK, CTR_NOAREA, CTR_OUTOFBOUNDS, CTR_LOWSNRATIO = 0, 101, 102, 103
CTR_NTOO_SMALL, CTR_SINGULAR, CTR_NOCONVERGE = 104, 105, 106
CTR_BADSHIFT, CTR_BADDATA = 107, 108
SKY_OK, SKY_NOSKYAREA, SKY_OUTOFBOUNDS, SKY_NOHISTOGRAM = 0, 201, 202, 203
SKY_FLAT_HIST, SKY_NSKY_TOO_SMALL, SKY_SINGULAR, SKY_NOCONVERGE = 204, 205, 206, 207
SKY_BADPARAMS = 212
APERT_OK, APERT_NOAPERT, APERT_OUTOFBOUNDS, APERT_NOSKYMODE = 0, 301, 302, 303
APERT_BADDATA = 305

MESSAGES = {
    CTR_NOAREA: "the centring box is off the image",
    CTR_OUTOFBOUNDS: "the centring box is partly off the image",
    CTR_LOWSNRATIO: "the signal-to-noise in the centring box is below minsnratio",
    CTR_NTOO_SMALL: "the centring box is too small for the fit",
    CTR_SINGULAR: "the centring fit is singular",
    CTR_NOCONVERGE: "the centring fit did not converge",
    CTR_BADDATA: "bad pixels (outside datamin/datamax) in the centring box",
    CTR_BADSHIFT: "the centre moved more than maxshift from where it started",
    SKY_NOSKYAREA: "the sky annulus has no area",
    SKY_OUTOFBOUNDS: "the sky annulus is off the image",
    SKY_NSKY_TOO_SMALL: "too few sky pixels survived rejection",
    SKY_NOHISTOGRAM: "the sky histogram could not be built",
    SKY_FLAT_HIST: "the sky histogram is flat",
    SKY_SINGULAR: "the fit to the sky histogram is singular",
    SKY_NOCONVERGE: "the fit to the sky histogram did not converge",
    SKY_BADPARAMS: "the fit to the sky histogram gave a non-physical answer",
    208: "histplot and radplot need the graphics cursor: the window, or --gcommands",
    209: "salgorithm file needs a sky file (phot --skyfile)",
    210: "the sky file has no line left for this star",
    211: "the sky file's line for this star is not x y msky stdev sskew nsky nsrej",
    APERT_NOAPERT: "the aperture is off the image",
    APERT_OUTOFBOUNDS: "the largest apertures are partly off the image",
    APERT_NOSKYMODE: "no sky value, so no magnitude",
    APERT_BADDATA: "bad pixels (outside datamin/datamax) in the aperture",
    401: "the fitting box is off the image",
    402: "the fitting box is partly off the image",
    403: "too few pixels to fit the model",
    404: "the fit of the model is singular",
    405: "the fit of the model did not converge",
    801: "there is no polygon of three vertices or more",
    802: "the polygon is partly off the image",
    803: "the polygon has no pixels: it is off the image, or reaches the middle of no line",
    804: "no sky value, so no magnitude",
    805: "bad pixels (outside datamin/datamax) in the polygon",
}


# ------------------------------------------------------------------ pars


@dataclass
class DataPars:
    """datapars: what the data are."""

    scale: float = 1.0                #: pixels per scale unit: 1 over datapars' scale
    fwhmpsf: float = 2.5
    sigma: float | None = None        #: INDEF
    datamin: float | None = None
    datamax: float | None = None
    epadu: float = 1.0
    readnoise: float = 0.0
    itime: float = 1.0
    noise: str = "poisson"            #: poisson or constant
    emission: bool = True             #: no: the features are below the sky


@dataclass
class CenterPars:
    """centerpars."""

    calgorithm: str = "centroid"
    cbox: float = 5.0
    cthreshold: float = 0.0
    minsnratio: float = 1.0
    cmaxiter: int = 10
    maxshift: float = 1.0
    clean: bool = False
    rclean: float = 1.0
    rclip: float = 2.0
    kclean: float = 3.0


@dataclass
class SkyPars:
    """fitskypars."""

    salgorithm: str = "centroid"
    annulus: float = 10.0
    dannulus: float = 10.0
    skyvalue: float = 0.0
    smaxiter: int = 10
    snreject: int = 50
    sloreject: float | None = 3.0     #: None is IRAF's INDEF: no lower rejection
    shireject: float | None = 3.0
    khist: float = 3.0
    binsize: float = 0.1
    smooth: bool = False
    sloclip: float = 0.0
    shiclip: float = 0.0
    rgrow: float = 0.0


@dataclass
class Center:
    x: float
    y: float
    xshift: float = 0.0
    yshift: float = 0.0
    xerr: float = float("nan")
    yerr: float = float("nan")
    ier: int = CTR_OK


@dataclass
class Sky:
    value: float = float("nan")
    sigma: float = float("nan")
    skew: float = float("nan")
    nsky: int = 0
    nreject: int = 0
    ier: int = SKY_OK


@dataclass
class Apertures:
    radii: list[float]
    sums: np.ndarray = field(repr=False)
    areas: np.ndarray = field(repr=False)
    flux: np.ndarray = field(repr=False)
    mag: np.ndarray = field(repr=False)
    merr: np.ndarray = field(repr=False)
    ier: int = APERT_OK
    #: With the image's variance and DQ (section 12): the variance of each
    #: aperture's sum, sum of weight^2 x VAR, and the DQ bits of its pixels.
    sumvar: np.ndarray | None = field(default=None, repr=False)
    dq: np.ndarray | None = field(default=None, repr=False)
    #: IRAF's AP_NMAXAP and AP_NMINAP: the largest aperture on the image,
    #: and the first with a bad pixel (nmax + 1 when none) -- they set each
    #: aperture's code in IRAF's file.
    nmax: int = 0
    nmin: int = 1

    def flux_error(self, sky, k: int) -> float:
        """The flux error of aperture k from the image's variance: its pixels'
        variance, sky photons and all, plus the uncertainty of the sky level
        subtracted under it -- sigma^2 area^2 / nsky, as IRAF has it."""
        if self.sumvar is None or not np.isfinite(self.flux[k]):
            return float("nan")
        level = (sky.sigma ** 2 * self.areas[k] ** 2 / sky.nsky
                 if sky.nsky > 0 and np.isfinite(sky.sigma) else 0.0)
        return float(np.sqrt(self.sumvar[k] + level))


def _trunc(value: float) -> int:
    """SPP's real-to-int assignment: truncation, as in Fortran."""
    return int(value)


# --------------------------------------------------------------- centring


def center(data: np.ndarray, x: float, y: float, pars: CenterPars | None = None,
           dpars: DataPars | None = None) -> Center:
    """apfitcenter: centroid, gauss, ofilter or none."""
    from . import advice

    pars, dpars = pars or CenterPars(), dpars or DataPars()
    if pars.calgorithm == "none":
        return Center(x, y)
    if pars.calgorithm not in ("centroid", "gauss", "ofilter"):
        advice.fail(f"calgorithm '{pars.calgorithm}' is not one of IRAF's",
                    "use centroid (IRAF's default), gauss, ofilter or none")

    ny, nx = data.shape
    # All in single precision and in IRAF's order: the last digit of a magnitude
    # follows the last digit of its centre.
    one = f32(1.0)
    cthreshold = (f32(0.0) if dpars.sigma is None or pars.cthreshold <= 0
                  else f32(f32(pars.cthreshold) * f32(dpars.sigma)))
    capert = f32(f32(pars.cbox) / f32(2.0))
    icpix = 2 * _trunc(max(one, f32(capert * f32(dpars.scale)))) + 1
    half = (icpix - 1) // 2
    # The PSF's sigma for gauss and ofilter, in IRAF's single precision.
    psf_sigma = f32(f32(CONVERT) * f32(dpars.fwhmpsf)) * f32(dpars.scale)

    wx, wy = f32(x), f32(y)
    owx, owy = xc_new, yc_new = wx, wy
    xerr = yerr = float("nan")
    ier = fier = CTR_OK
    lowsnr = False
    niter = 0
    while True:
        # ap_ctrpix: the box around the current centre.
        if (owx - half > nx or owx + half < 1 or owy - half > ny or owy + half < 1):
            return Center(x, y, ier=CTR_NOAREA)
        c1 = _trunc(max(one, min(f32(nx), f32(owx - half))) + f32(0.5))
        c2 = _trunc(min(f32(nx), max(one, f32(owx + half))) + f32(0.5))
        l1 = _trunc(max(one, min(f32(ny), f32(owy - half))) + f32(0.5))
        l2 = _trunc(min(f32(ny), max(one, f32(owy + half))) + f32(0.5))
        box = data[l1 - 1:l2, c1 - 1:c2].astype(f32)
        bnx, bny = c2 - c1 + 1, l2 - l1 + 1
        cxc, cyc = f32(f32(owx - f32(c1)) + one), f32(f32(owy - f32(l1)) + one)

        if not np.isfinite(box).all():
            # Blank pixels: IRAF has none; treat them as bad data and keep the
            # position rather than centring on an undefined marginal.
            return Center(x, y, ier=CTR_BADDATA)
        ier = CTR_OK
        low = -np.inf if dpars.datamin is None else dpars.datamin
        high = np.inf if dpars.datamax is None else dpars.datamax
        if box.min() < low or box.max() > high:
            ier = CTR_BADDATA
        elif bnx < icpix or bny < icpix:
            ier = CTR_OUTOFBOUNDS

        if pars.clean:
            box = _clean(box, cxc, cyc, pars, dpars).astype(f32)

        # The threshold: the box minimum, or the lowest row median when a
        # cthreshold is set; everything at or below it counts for nothing.
        if dpars.emission:
            floor = box.min() if cthreshold <= 0 else _row_medians(box).min()
            box = np.maximum(box - f32(floor + cthreshold), f32(0.0))
        else:
            # Absorption: turned over about the top, which becomes zero.
            top = box.max() if cthreshold <= 0 else _row_medians(box).max()
            box = np.maximum(-box + f32(top - cthreshold), f32(0.0))

        lowsnr = _snratio(box, dpars) < pars.minsnratio

        if pars.calgorithm == "centroid":
            # ap_mctr1d unless a cthreshold is asked for -- even when there is
            # no sigma to turn it into counts, as in IRAF.
            marginal = _cmmarg if pars.cthreshold <= 0 else _cmarg
            xc, xerr = marginal(_run(box, 0) / f32(bny), f32(dpars.epadu))
            yc, yerr = marginal(_run(box, 1) / f32(bnx), f32(dpars.epadu))
            if np.isnan(xerr):
                xc = cxc
            if np.isnan(yerr):
                yc = cyc
            fier = CTR_OK
        elif pars.calgorithm == "gauss":
            fier, xc, yc, xerr, yerr = _gctr1d(box, psf_sigma, pars.cmaxiter)
        else:
            fier, xc, yc, xerr, yerr = _lgctr1d(box, cxc, cyc, psf_sigma,
                                                pars.cmaxiter, dpars.epadu, dpars.sigma)
        if xc is None:              # the fit did not run: IRAF keeps the last centre
            xc, yc = cxc, cyc

        xc = max(f32(0.5), min(f32(bnx + 0.5), f32(xc)))
        yc = max(f32(0.5), min(f32(bny + 0.5), f32(yc)))
        xshift, yshift = f32(xc - cxc), f32(yc - cyc)
        xc_new, yc_new = f32(xshift + owx), f32(yshift + owy)
        owx, owy = xc_new, yc_new
        niter += 1
        if ((fier not in (CTR_OK, CTR_NOCONVERGE)) or niter >= pars.cmaxiter
                or (abs(xshift) < 1.0 and abs(yshift) < 1.0)):
            break

    if fier != CTR_OK:
        return Center(x, y, ier=fier)
    result = Center(float(xc_new), float(yc_new), float(f32(xc_new - wx)),
                    float(f32(yc_new - wy)), xerr, yerr)
    if ier == CTR_BADDATA:
        result.ier = CTR_BADDATA
    elif lowsnr:
        result.ier = CTR_LOWSNRATIO
    elif (abs(result.xshift) > pars.maxshift * dpars.scale
          or abs(result.yshift) > pars.maxshift * dpars.scale):
        result.ier = CTR_BADSHIFT
    elif ier == CTR_OUTOFBOUNDS:
        result.ier = CTR_OUTOFBOUNDS
    return result


def _clean(pix: np.ndarray, cxc: float, cyc: float, pars: CenterPars,
           dpars: DataPars) -> np.ndarray:
    """ap_clean: replace a pixel by its mirror image through the brightest
    pixel when it is brighter by more than the noise allows (ap_cclean for
    noise = constant, ap_pclean for poisson). Nothing without a sigma."""
    sigma = dpars.sigma
    if sigma is None or (dpars.noise == "constant" and sigma <= 0):
        return pix
    pix = pix.copy()
    ny, nx = pix.shape
    # ap_2dalimr -- which, as IRAF's does, never looks at the first row.
    ixc = jyc = 1
    mindat = maxdat = pix[0, 0]
    for j in range(2, ny + 1):
        for i in range(1, nx + 1):
            v = pix[j - 1, i - 1]
            if v < mindat:
                mindat = v
            elif v > maxdat:
                maxdat, ixc, jyc = v, i, j
    if abs(cxc - ixc) > pars.maxshift or abs(cyc - jyc) > pars.maxshift:
        ixc, jyc = int(cxc), int(cyc)
    rclean2 = nlfit.square(dpars.scale * pars.rclean)
    rclip2 = nlfit.square(dpars.scale * pars.rclip)
    ksigma = f32(f32(pars.kclean) * f32(sigma))
    ksigma2 = ksigma * ksigma
    padu = f32(dpars.epadu)
    poisson = dpars.noise != "constant"
    for j in range(1, ny + 1):
        jj = 2 * jyc - j
        if jj < 1 or jj > ny:
            continue
        for i in range(1, ixc + 1):
            ii = 2 * ixc - i
            if ii < 1 or ii > nx:
                continue
            r2 = (i - ixc) ** 2 + (j - jyc) ** 2
            a, b = pix[j - 1, i - 1], pix[jj - 1, ii - 1]
            if poisson and rclean2 < r2 <= rclip2:
                if b > f32(a + np.sqrt(f32(f32(a / padu) + ksigma2))):
                    pix[jj - 1, ii - 1] = a
                elif a > f32(b + np.sqrt(f32(f32(b / padu) + ksigma2))):
                    pix[j - 1, i - 1] = b
            if r2 > rclip2:
                a, b = pix[j - 1, i - 1], pix[jj - 1, ii - 1]
                if b > f32(a + ksigma):
                    pix[jj - 1, ii - 1] = a
                elif a > f32(b + ksigma):
                    pix[j - 1, i - 1] = b
    return pix


def _marginals(pix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ap_mkmarg: column and row sums, summed in order in single precision."""
    ny, nx = pix.shape
    xm = np.zeros(nx, dtype=f32)
    ym = np.zeros(ny, dtype=f32)
    for j in range(ny):
        xm = (xm + pix[j]).astype(f32)
    for i in range(nx):
        ym = (ym + pix[:, i]).astype(f32)
    return xm, ym


def _expf(v) -> np.float32:
    """A REAL's exp as IRAF's f2c-built code takes it: C's double exp,
    rounded when stored."""
    return f32(math.exp(float(v)))


def _cgauss1d(x, p):
    """cgauss1d: amplitude, centre, variance and a constant."""
    r2 = f32(36.0) if p[2] == 0 else f32(nlfit.square(x - p[1]) / f32(f32(2.0) * p[2]))
    if abs(r2) > 25.0:
        return p[3]
    # C promotes from the exp on: one rounding, at the store.
    return f32(float(p[0]) * math.exp(-float(r2)) + float(p[3]))


def _cdgauss1d(x, p):
    dx = f32(x - p[1])
    r2 = f32(36.0) if p[2] == 0 else f32(f32(dx * dx) / f32(f32(2.0) * p[2]))
    if abs(r2) > 25.0:
        return p[3], (f32(0), f32(0), f32(0), f32(1))
    d1 = _expf(-r2)
    z = f32(p[0] * d1)
    return f32(z + p[3]), (d1, f32(f32(z * dx) / p[2]), f32(f32(z * r2) / p[2]), f32(1))


def _alimr(a: np.ndarray) -> tuple[np.float32, np.float32, int, int]:
    """ap_alimr: min, max and the 1-based index of each (first occurrence)."""
    return a.min(), a.max(), int(np.argmin(a)) + 1, int(np.argmax(a)) + 1


def _gctr1d(pix: np.ndarray, sigma, maxiter: int):
    """ap_gctr1d: a gaussian of the PSF's sigma, plus a constant, fitted to
    each marginal by IRAF's nlfit."""

    ny, nx = pix.shape
    if nx < 3 or ny < 3:
        return CTR_NTOO_SMALL, None, None, float("nan"), float("nan")
    xm, ym = _marginals(pix)
    # Each marginal is divided by its own length -- unlike the centroid's,
    # which are means.
    xm = (xm / f32(nx)).astype(f32)
    ym = (ym / f32(ny)).astype(f32)
    out, stats = [], []
    for m, n in ((xm, nx), (ym, ny)):
        lo, hi, _, imax = _alimr(m)
        p = [f32(hi - lo), f32(imax), nlfit.square(sigma), lo]
        fit = nlfit.NLFit(_cgauss1d, _cdgauss1d, p, [0, 1, 3], 0.001, maxiter)
        xs = np.arange(1, n + 1, dtype=f32)
        stats.append(fit.fit(xs, m))
        dp = fit.errors(m, fit.vector(xs))
        err = float(f32(float(dp[1]) / math.sqrt(n)))
        out += [float(fit.param[1]), err if err <= n else float("nan")]
    if nlfit.NO_DEG_FREEDOM in stats:
        fier = CTR_NTOO_SMALL
    elif nlfit.SINGULAR in stats:
        fier = CTR_SINGULAR
    elif nlfit.NOT_DONE in stats:
        fier = CTR_NOCONVERGE
    else:
        fier = CTR_OK
    return fier, out[0], out[2], out[1], out[3]


def _lgctr1d(pix: np.ndarray, cx: float, cy: float, sigma, maxiter: int, norm: float,
             skysigma: float | None):
    """ap_lgctr1d: optimal filtering of each marginal with a triangle the
    width of the PSF (aptopt)."""
    ny, nx = pix.shape
    xm, ym = _marginals(pix)
    results = []
    iters = []
    for m, n, c in ((xm, nx, cx), (ym, ny, cy)):
        total = _asum(m)
        m = (m / f32(n)).astype(f32)
        niter, centre = aptopt(m, f32(c), sigma, 0.001, maxiter, True)
        iters.append(niter)
        if total <= 0:
            err = float("nan")
        else:
            # 4 sqrt(pi), folded by f2c into one single precision constant.
            constant = (f32(0.0) if skysigma is None else
                        f32(f32(sigma * f32(4.0 * SQRTOFPI)) * nlfit.square(skysigma)))
            ratio = f32(constant / total)
            spread = f32(nlfit.square(sigma) / f32(total * f32(norm)))
            err = float(f32(math.sqrt(float(max(spread, f32(ratio * spread))))))
            if err > n:
                err = float("nan")
        results += [float(centre), err]
    if min(iters) < 0:
        fier = CTR_SINGULAR
    elif max(iters) > maxiter:
        fier = CTR_NOCONVERGE
    else:
        fier = CTR_OK
    return fier, results[0], results[2], results[1], results[3]


def _asum(a) -> np.float32:
    """asumr: a sum in order, in single precision."""
    total = f32(0.0)
    for v in a:
        total = f32(total + v)
    return total


def _adot(a, b) -> np.float32:
    total = f32(0.0)
    for u, v in zip(a, b, strict=True):
        total = f32(total + f32(u * v))
    return total


def _profile_weight(npix: int, centre, sigma, ortho: bool) -> np.ndarray:
    """mkt_prof_derv: the derivative of a triangle of the PSF's width,
    optionally made orthogonal to a constant and to the triangle itself."""
    width = f32(sigma * f32(2.35))
    x = ((np.arange(1, npix + 1, dtype=f32) - f32(centre)) / width).astype(f32)
    tri = np.where(np.abs(x) <= 1.0, f32(1.0) - np.abs(x), f32(0.0)).astype(f32)
    weight = (x * tri).astype(f32)
    if ortho:
        weight = (weight + f32(-_asum(weight) / f32(npix))).astype(f32)
        tri = (tri + f32(-_asum(tri) / f32(npix))).astype(f32)
        coef = _adot(tri, tri)
        coef = f32(1.0) if coef <= 0 else f32(_adot(weight, tri) / coef)
        weight = (weight - (tri * coef).astype(f32)).astype(f32)
        coef = _adot(weight, weight)
        coef = f32(1.0) if coef <= 0 else np.sqrt(f32(f32(1.0) / coef))
        weight = (weight * coef).astype(f32)
    return weight


def _qzero(x, y):
    """apqzero: the root of the parabola through three points, from x[0]."""
    x2, x3 = f32(x[1] - x[0]), f32(x[2] - x[0])
    y2, y3 = f32(y[1] - y[0]), f32(y[2] - y[0])
    det = f32(f32(x2 * x3) * f32(x2 - x3))
    if abs(det) > 0.0:
        a = f32(f32(f32(x3 * y2) - f32(x2 * y3)) / det)
        b = f32(-f32(f32(f32(x3 * x3) * y2) - f32(f32(x2 * x2) * y3)) / det)
        c = f32(f32(a * y[0]) / f32(b * b))
        if abs(c) > 0.125:
            root = float(f32(f32(1.0) - f32(f32(4.0) * c)))
            root = math.sqrt(root) if root >= 0 else float("nan")
            return f32(float(f32(-b / f32(f32(2.0) * a))) * (1.0 - root))
        return f32(f32(-(y[0] / b)) * f32(f32(1.0) + c))
    if abs(y3) > 0.0:
        return f32(f32(-y[0] * x3) / y3)
    return f32(0.0)


def aptopt(data: np.ndarray, centre, sigma, tol: float, maxiter: int,
           ortho: bool) -> tuple[int, np.float32]:
    """aptopt: the zero of the data's correlation with the derivative of a
    triangle, bracketed and then found by repeated parabolas. Returns the
    iteration count (-1 when it cannot be bracketed, > maxiter when it did
    not converge) and the centre."""
    data = np.asarray(data, dtype=f32)
    npix = data.size
    sigma = f32(sigma)
    gap = f32(tol)
    if sigma <= 0:
        return -1, f32(centre)
    x = [f32(centre), f32(0), f32(0)]
    s = [f32(0), f32(0), f32(0)]
    s[0] = _adot(_profile_weight(npix, x[0], sigma, ortho), data)
    if s[0] == 0.0:
        return 0, x[0]
    s[2] = s[0]
    i = 1
    while s[2] * s[0] >= 0.0 and i <= 3:
        s[2], x[2] = s[0], x[0]
        x[0] = f32(x[2] + (sigma if s[2] >= 0 else -sigma))
        s[0] = _adot(_profile_weight(npix, x[0], sigma, ortho), data)
        if s[0] == 0.0:
            return 0, x[0]
        i += 1
    if s[2] * s[0] > 0.0:
        return -1, f32(centre)
    delx = f32(x[0] - x[2])
    x[1] = f32(x[2] - f32(f32(s[2] * delx) / f32(s[0] - s[2])))
    s[1] = _adot(_profile_weight(npix, x[1], sigma, ortho), data)
    if s[1] == 0.0:
        return 1, x[1]
    iteration = 2
    while iteration <= maxiter:
        if s[1] == 0.0:
            break
        if abs(f32(x[1] - x[0])) <= gap or abs(f32(x[2] - x[1])) <= gap:
            break
        newx = f32(x[0] + _qzero(x, s))
        news = _adot(_profile_weight(npix, newx, sigma, ortho), data)
        if s[0] * s[1] > 0.0:
            s[0], x[0] = s[1], x[1]
        else:
            s[2], x[2] = s[1], x[1]
        s[1], x[1] = news, newx
        iteration += 1
    return iteration, x[1]


def _snratio(box: np.ndarray, dpars: DataPars) -> float:
    """ap_csnratio, with the sky taken as zero: ap_pratio for the poisson
    noise model, ap_cratio (the sky's sigma alone) for constant."""
    signal = float(_run(box.ravel()))
    noise2 = 0.0 if dpars.noise == "constant" else abs(signal / dpars.epadu)
    if dpars.sigma is not None:
        noise2 += box.size * dpars.sigma ** 2
    if signal <= 0:
        return 0.0
    if noise2 <= 0:
        return np.inf
    return signal / np.sqrt(noise2)


def _run(a: np.ndarray, axis: int = 0):
    """A sum in single precision, one value after the other, as asumr's loop."""
    return np.add.accumulate(a, axis=axis, dtype=f32).take(-1, axis=axis)


def _row_medians(box: np.ndarray) -> np.ndarray:
    """amedr of each line: of an even number, the lower of the two in the middle."""
    return np.sort(box, axis=1)[:, (box.shape[1] + 1) // 2 - 1]


def _cmmarg(a: np.ndarray, norm) -> tuple[float, float]:
    """ap_cmmarg: centroid of a marginal, using only what is above its mean."""
    mean = f32(_run(a) / f32(a.size))
    val = a - mean
    return _centroid(np.where(val > 0, val, f32(0.0)), norm, f32(mean * f32(a.size)))


def _cmarg(a: np.ndarray, norm) -> tuple[float, float]:
    """ap_cmarg: centroid of a marginal, every point weighted by its value."""
    return _centroid(a, norm, f32(0.0))


def _centroid(val: np.ndarray, norm, rest) -> tuple[float, float]:
    """The first moment of a marginal and its error; `rest` is the light that is
    in the noise and not in the moments."""
    n = val.size
    if not (val > 0).any():
        return (1.0 + n) / 2.0, float("nan")
    i = np.arange(1, n + 1)
    sumi = _run(val)
    xc = f32(_run(val * i.astype(f32)) / sumi)
    err = f32(f32(_run(val * (i * i).astype(f32)) / sumi) - f32(xc * xc))
    if err <= 0:
        return float(xc), 0.0
    err = f32(np.sqrt(f32(err / f32(f32(sumi + rest) * f32(norm)))))
    return float(xc), (float(err) if err <= n else float("nan"))


# ---------------------------------------------------------------- the sky


def fitsky(data: np.ndarray, x: float, y: float, pars: SkyPars | None = None,
           dpars: DataPars | None = None, cursor=None, skyfile=None) -> Sky:
    """apfitsky: every algorithm of IRAF's fitskypars. histplot and radplot
    read the graphics cursor (`cursor`, a core.fitsky.Cursor) and file reads
    `skyfile`; without them they fail as IRAF does, with the star flagged.
    See core/fitsky.py."""
    from . import advice, fitsky

    pars, dpars = pars or SkyPars(), dpars or DataPars()
    if pars.salgorithm not in fitsky.ALGORITHMS:
        advice.fail(f"salgorithm '{pars.salgorithm}' is not available",
                    "use one of " + ", ".join(fitsky.ALGORITHMS))
    return fitsky.fitsky(data, x, y, pars, dpars, cursor, skyfile)


# --------------------------------------------------------------- apertures


def apertures(data: np.ndarray, x: float, y: float, radii: list[float], sky: Sky,
              zmag: float = 25.0, dpars: DataPars | None = None,
              variance: np.ndarray | None = None,
              quality: np.ndarray | None = None, weighting: str = "constant") -> Apertures:
    """apmag: the sums, areas, magnitudes and errors of a set of apertures.

    A pixel at distance r from the centre counts with weight
    clip(radius - (r - 0.5), 0, 1): whole inside, nothing outside, and a
    linear share across the last pixel -- IRAF's approximation to the area
    of the pixel that the circle covers.

    With the image's `variance`, each sum's variance is the same weights,
    squared, over it; with its `quality`, each aperture's DQ is the bits of
    the pixels it touches. IRAF's own error, merr, is untouched.

    With `weighting` cone or gauss (wphot), each pixel counts also by the
    star's profile there over the pixel's variance (_optimal).
    """
    dpars = dpars or DataPars()
    radii = sorted(float(r) for r in radii)
    scaled = np.array(radii) * dpars.scale
    ny, nx = data.shape
    nap = len(radii)
    sums, areas = np.zeros(nap), np.zeros(nap)
    flux = np.full(nap, np.nan)
    mag, merr = np.full(nap, np.nan), np.full(nap, np.nan)

    # ap_photpix: the largest aperture whose box is on the image.
    nmax = 0
    for k in range(nap, 0, -1):
        half = scaled[k - 1]
        if (x - half >= 0.5 and x + half <= nx + 0.5
                and y - half >= 0.5 and y + half <= ny + 0.5):
            nmax = k
            break
    sumvar = None if variance is None else np.full(nap, np.nan)
    bits = None if quality is None else np.zeros(nap, dtype=np.int64)
    if nmax == 0:
        return Apertures(radii, sums, areas, flux, mag, merr, APERT_NOAPERT, sumvar, bits)
    half = scaled[nmax - 1]
    c1 = _trunc(max(1.0, min(float(nx), x - half)))
    c2 = _trunc(min(float(nx), max(1.0, x + half + 0.5)))
    l1 = _trunc(max(1.0, min(float(ny), y - half)))
    l2 = _trunc(min(float(ny), max(1.0, y + half + 0.5)))
    box = data[l1 - 1:l2, c1 - 1:c2].astype(np.float32).astype(np.float64)
    # apmeasure: the distances in single precision from the box's own
    # corner, the square root in double rounded once, the sums in double --
    # so the areas and sums agree with IRAF's to the last digit it prints.
    f32 = np.float32
    xc = f32(f32(x) - f32(c1 - 1))
    yc = f32(f32(y) - f32(l1 - 1))
    jj, ii = np.mgrid[1:l2 - l1 + 2, 1:c2 - c1 + 2]
    dx = (ii.astype(f32) - xc).astype(f32)
    dy = (jj.astype(f32) - yc).astype(f32)
    r2 = (dx * dx + dy * dy).astype(f32)
    r = (np.sqrt(r2.astype(np.float64)) - 0.5).astype(f32)
    apmaxsq = nlfit.square(f32(scaled[nmax - 1]) + f32(0.5))
    inside_max = r2 <= apmaxsq
    low = -np.inf if dpars.datamin is None else dpars.datamin
    high = np.inf if dpars.datamax is None else dpars.datamax
    nmin = nmax + 1
    vbox = (None if variance is None
            else np.asarray(variance, dtype=np.float64)[l1 - 1:l2, c1 - 1:c2])
    qbox = None if quality is None else np.asarray(quality)[l1 - 1:l2, c1 - 1:c2]
    profile = None if weighting == "constant" else _optimal(box, r2, weighting, dpars)
    for k in range(nmax):
        weight = (np.clip((f32(scaled[k]) - r).astype(f32), 0.0, 1.0)
                  * ((r <= f32(scaled[k])) & inside_max)).astype(np.float64)
        covered = weight > 0
        if profile is not None:
            # The sums are brought back to counts by the whole profile's light.
            reach = (r <= f32(scaled[k])) & inside_max
            over = float((profile[0] * profile[1])[reach].sum())
            norm = float(profile[0][reach].sum()) / over if over > 0 else 0.0
            weight = weight * profile[1] * norm
        sums[k] = float((weight * box).sum())
        areas[k] = float(weight.sum())
        if vbox is not None:
            sumvar[k] = float((weight ** 2 * vbox).sum())
        if qbox is not None:
            bits[k] = int(np.bitwise_or.reduce(qbox[covered].astype(np.int64))) \
                if covered.any() else 0
        inside = box[covered]
        if nmin > nmax and ((inside < low) | (inside > high) | ~np.isfinite(inside)).any():
            nmin = k + 1

    ier = APERT_OK if nmax == nap else APERT_OUTOFBOUNDS
    if not np.isfinite(sky.value):
        return Apertures(radii, sums, areas, flux, mag, merr, APERT_NOSKYMODE, sumvar, bits,
                         nmax, nmin)
    if ier == APERT_OK and nmin <= nmax:
        ier = APERT_BADDATA
    usable = min(nmin - 1, nmax)
    _fill_magnitudes(flux, mag, merr, sums, areas, usable, sky, zmag, dpars)
    return Apertures(radii, sums, areas, flux, mag, merr, ier, sumvar, bits, nmax, nmin)


WEIGHTS = ("constant", "cone", "gauss")


def _optimal(box, r2, weighting: str, dpars: DataPars) -> tuple[np.ndarray, np.ndarray]:
    """ap_gmeasure and ap_tmeasure: the star's profile at each pixel -- a
    gaussian of the FWHM, or a cone that ends a FWHM away -- and that over the
    pixel's variance, its own photons and the read noise.

    With datamin or datamax IRAF runs another copy of the gaussian
    (ap_bgmeasure) where a pixel below zero takes away from the read noise
    instead of counting for none; here it counts for none in both."""
    f32 = np.float32
    width = f32(f32(dpars.fwhmpsf) * f32(dpars.scale))
    if weighting == "gauss":
        sigsq = f32(nlfit.square(width) / f32(2.772588))
        profile = np.exp(-(r2 / sigsq).astype(np.float64)).astype(f32)
    else:
        r = np.sqrt(r2.astype(np.float64)).astype(f32)
        profile = np.maximum(f32(1.0) - r / width, f32(0.0))
    noise = nlfit.square(f32(f32(dpars.readnoise) / f32(dpars.epadu)))
    variance = np.maximum(box, 0.0).astype(f32) / f32(dpars.epadu) + noise
    good = variance > 0
    profile = np.where(good, profile, f32(0.0))
    weight = np.where(good, profile / np.where(good, variance, f32(1.0)), f32(0.0))
    return profile.astype(np.float64), weight.astype(np.float64)


def _fill_magnitudes(flux, mag, merr, sums, areas, usable, sky, zmag, dpars) -> None:
    """apcopmags: the first `usable` apertures' flux, magnitude and error. With
    noise constant the star's photons are left out of the error, as in IRAF.

    With emission off (apconmags) the magnitude is of the light missing, and
    its noise is that of the photons there are and of the reading. IRAF divides
    that noise by the counts in the aperture instead of by what is missing, so
    its error is too small by their ratio; here it is by what is missing."""
    sigma = sky.sigma if np.isfinite(sky.sigma) else None
    poisson = dpars.noise != "constant"
    for k in range(usable):
        f = sums[k] - areas[k] * sky.value
        flux[k] = f
        if not dpars.emission:
            f = -f
        if not f > 0:
            continue
        if dpars.emission:
            err = areas[k] * sigma ** 2 if sigma is not None else 0.0
            err += f / dpars.epadu if poisson else 0.0
        else:
            err = areas[k] * (dpars.readnoise / dpars.epadu) ** 2
            err += abs(sums[k]) / dpars.epadu if poisson else 0.0
        if sky.nsky > 0 and sigma is not None:
            err += sigma ** 2 * areas[k] ** 2 / sky.nsky
        merr[k] = 1.0857 * np.sqrt(err) / f if err > 0 else 0.0
        mag[k] = zmag - 2.5 * np.log10(f) + 2.5 * np.log10(dpars.itime)


def magnitudes(radii, sums, areas, sky: Sky, zmag: float, dpars: DataPars, ier: int, nmax: int,
               nmin: int) -> Apertures:
    """Apertures from sums made elsewhere, as radprof makes them."""
    nap = len(radii)
    flux, mag, merr = (np.full(nap, np.nan) for _ in range(3))
    _fill_magnitudes(flux, mag, merr, sums, areas, min(nmin - 1, nmax), sky, zmag, dpars)
    return Apertures(radii, sums, areas, flux, mag, merr, ier, None, None, nmax, nmin)
