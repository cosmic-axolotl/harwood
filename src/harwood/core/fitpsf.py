"""IRAF's fitpsf: a model fitted to each star's pixels.

From apphot/fitpsf (apsffit.x, apsfradgauss.x, apsfelgauss.x, apsfmoments.x,
apfbuf.x) and aputil (apnlfuncs.x, apvectors.x) of iraf-community 2.18, in
single precision and in IRAF's order, through IRAF's own nlfit: a round
gaussian on a constant sky, an elliptical one, or the moments of the box.

The parameters are IRAF's. Its errors are not errors: apsfradgauss.x takes the
square root of the error of the variance where the error of sigma is wanted,
and then divides every error by the square root of the number of pixels, which
the fit has already taken into account. They are kept, in `iraf_errors`, for
IRAF's own file; `errors` are the fit's. Two slips of apsfelgauss.x are put
right: when it exchanges the two sigmas, to have the larger first, it leaves
their errors where they were, and a star elongated exactly along y keeps the
angle 0.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields

import numpy as np

from . import apphot, nlfit, photsession

f32 = np.float32
MAX_REAL = f32(0.99e37)
TOL = 0.001
OK, NOPSFAREA, OUTOFBOUNDS, NPSF_TOO_SMALL, PSF_SINGULAR, PSF_NOCONVERGE = (
    0, 401, 402, 403, 404, 405)
FUNCTIONS = ("radgauss", "elgauss", "moments")
#: The parameters in the order the fit has them.
NAMES = {"radgauss": ("amplitude", "x", "y", "rsigma", "sky"),
         "elgauss": ("amplitude", "x", "y", "xsigma", "ysigma", "rot", "sky"),
         "moments": ("amplitude", "x", "y", "rgyrat", "ellip", "rot", "sky")}
#: FWHM of a gaussian over its sigma.
FWHM = 2.0 * math.sqrt(2.0 * math.log(2.0))


@dataclass
class PsfPars:
    function: str = "radgauss"
    box: float = 7.0
    maxiter: int = 50
    nreject: int = 0
    kreject: float = 3.0


@dataclass
class Fit:
    function: str
    ier: int
    values: dict = field(default_factory=dict)
    errors: dict = field(default_factory=dict)
    iraf_errors: dict = field(default_factory=dict)
    npix: int = 0
    nreject: int = 0

    @property
    def fwhm(self) -> float:
        """Of the gaussian fitted, in pixels; an ellipse's is its axes' geometric mean."""
        v = self.values
        if self.function == "radgauss":
            return FWHM * v["rsigma"]
        if self.function == "elgauss":
            return FWHM * math.sqrt(v["xsigma"] * v["ysigma"])
        return math.nan


# ------------------------------------------------------------- the functions


def _exp(r2) -> np.ndarray:
    return np.exp(-r2.astype(np.float64))


def gaussr(x, p) -> np.ndarray:
    dx, dy = x[0] - p[1], x[1] - p[2]
    if p[3] == 0:
        return np.full(dx.size, p[4], dtype=f32)
    r2 = (dx * dx + dy * dy) / f32(f32(2.0) * p[3])
    # C promotes from the exp on: one rounding, at the store.
    return np.where(np.abs(r2) > 25.0, p[4],
                    (float(p[0]) * _exp(r2) + float(p[4])).astype(f32))


def dgaussr(x, p):
    dx, dy = x[0] - p[1], x[1] - p[2]
    one, none = np.ones(dx.size, dtype=f32), np.zeros(dx.size, dtype=f32)
    if p[3] == 0:
        return np.full(dx.size, p[4], dtype=f32), [none, none, none, none, one]
    r2 = (dx * dx + dy * dy) / f32(f32(2.0) * p[3])
    d1 = np.where(np.abs(r2) > 25.0, f32(0), _exp(r2).astype(f32))
    z = p[0] * d1
    return z + p[4], [d1, z * dx / p[3], z * dy / p[3], z * r2 / p[3], one]


def elgauss(x, p) -> np.ndarray:
    dx, dy = x[0] - p[1], x[1] - p[2]
    if p[3] == 0 or p[4] == 0:
        return np.full(dx.size, p[6], dtype=f32)
    crot, srot = f32(math.cos(p[5])), f32(math.sin(p[5]))
    xt = dx * crot + dy * srot
    yt = -dx * srot + dy * crot
    r2 = (xt * xt / p[3] + yt * yt / p[4]) / f32(2.0)
    return np.where(np.abs(r2) > 25.0, p[6],
                    (float(p[0]) * _exp(r2) + float(p[6])).astype(f32))


def delgauss(x, p):
    dx, dy = x[0] - p[1], x[1] - p[2]
    one, none = np.ones(dx.size, dtype=f32), np.zeros(dx.size, dtype=f32)
    sigx2, sigy2 = p[3], p[4]
    if sigx2 == 0 or sigy2 == 0:
        return np.full(dx.size, p[6], dtype=f32), [none] * 6 + [one]
    two, unit = f32(2.0), f32(1.0)
    crot, srot = f32(math.cos(p[5])), f32(math.sin(p[5]))
    crot2, srot2 = f32(crot * crot), f32(srot * srot)
    a = f32(crot2 / sigx2 + srot2 / sigy2)
    b = f32(two * crot * srot * (unit / sigx2 - unit / sigy2))
    c = f32(srot2 / sigx2 + crot2 / sigy2)
    dx2, dy2 = dx * dx, dy * dy
    r2 = f32(0.5) * (a * dx2 + b * dx * dy + c * dy2)
    d1 = np.where(np.abs(r2) > 25.0, f32(0), _exp(r2).astype(f32))
    z = p[0] * d1
    cross = two * crot * srot
    return z + p[6], [
        d1, z * (two * a * dx + b * dy), z * (b * dx + two * c * dy),
        z * (crot2 * dx2 + cross * dx * dy + srot2 * dy2) / (two * sigx2 * sigx2),
        z * (srot2 * dx2 - cross * dx * dy + crot2 * dy2) / (two * sigy2 * sigy2),
        z * (b * dx2 + two * (c - a) * dx * dy - b * dy2), one]


def _sum(a) -> np.float32:
    """asumr: in order, in single precision."""
    return np.add.accumulate(a, dtype=f32)[-1] if len(a) else f32(0)


class _Fit(nlfit.NLFit):
    """nlfit with functions of all the pixels at once; each sum is still
    taken pixel by pixel, in IRAF's order."""

    def _accumulate(self, x, z, w):
        self.alpha[:] = 0
        self.beta[:] = 0
        self.npts = len(z)
        z0, deriv = self.dfunc(x, self.param)
        dz = z - z0
        for a in range(self.nfit):
            wt = deriv[self.plist[a]] * w
            for k, b in enumerate(range(a, self.nfit)):
                self.alpha[k, a] = _sum(wt * deriv[self.plist[b]])
            self.beta[a] = _sum(dz * wt)
        nfree = self.npts - self.nfit
        return f32(0.0) if nfree <= 0 else f32(_sum(w * dz * dz) / f32(nfree))

    def _residuals(self, x, z, w):
        dz = z - self.func(x, self.trial)
        nfree = len(z) - self.nfit
        return f32(0.0) if nfree <= 0 else f32(_sum(dz * dz * w) / f32(nfree))

    def vector(self, x):
        return self.func(x, self.param)


# ------------------------------------------------------------------- the fit


def _limits(pix, w, low, high):
    """ap_wlimr: the extremes of the good pixels and where they are, from 1;
    the bad ones lose their weight, in place."""
    dmin, dmax, imin, imax = high, low, 1, 1
    for i, value in enumerate(pix):
        if value < low or value > high:
            w[i] = 0
        elif value < dmin:
            dmin, imin = value, i + 1
        elif value > dmax:
            dmax, imax = value, i + 1
    return dmin, dmax, imin, imax


def _gaussian(box, function, pars, dpars, low, high):
    """apsfradgauss and apsfelgauss: ier, parameters, errors, IRAF's errors, rejected."""
    ny, nx = box.shape
    names = NAMES[function]
    npar = len(names)
    if box.size < npar:
        return NPSF_TOO_SMALL, None, None, None, 0
    pix = box.ravel()
    jj, ii = np.mgrid[1:ny + 1, 1:nx + 1]
    x = (ii.ravel().astype(f32), jj.ravel().astype(f32))
    w = np.ones(pix.size, dtype=f32)
    if dpars.noise == "poisson":
        w = np.maximum(pix, f32(0))
        if dpars.epadu > 0:
            w = w / f32(dpars.epadu)
        w = w + nlfit.square(f32(f32(dpars.readnoise) / f32(dpars.epadu)))
        w = np.where(w > 0, f32(1.0) / np.where(w > 0, w, f32(1.0)), f32(1.0)).astype(f32)
    dmin, dmax, imin, imax = _limits(pix, w, low, high)
    if not dpars.emission:
        dmin, dmax, imax = dmax, dmin, imin
    row = imax // nx if imax % nx == 0 else imax // nx + 1
    width = f32(nlfit.square(f32(f32(dpars.fwhmpsf) * f32(dpars.scale))) / f32(4.0))
    par = [f32(dmax - dmin), f32(imax - (row - 1) * nx), f32(row), width]
    par += [dmin] if function == "radgauss" else [width, f32(0.0), dmin]
    functions = (gaussr, dgaussr) if function == "radgauss" else (elgauss, delgauss)
    rejected = 0

    def once(par):
        fit = _Fit(*functions, par, range(npar), TOL, pars.maxiter)
        return fit, fit.fit(x, pix, w)

    with np.errstate(all="ignore"):
        fit, stat = once(par)
        if pars.nreject > 0 and pars.kreject > 0:
            for _ in range(pars.nreject):
                res = pix - fit.vector(x)
                chisqr, sumw = _sum(w * res * res), _sum(w)
                if sumw <= 0 or chisqr <= 0:
                    break
                cut = f32(f32(pars.kreject) * f32(math.sqrt(f32(chisqr / sumw))))
                out = ((res < -cut) | (res > cut)) & (w > 0)
                if not out.any():
                    break
                w[out] = 0
                rejected += int(out.sum())
                fit, stat = once(fit.param)
        raw = fit.statistics(pix, fit.vector(x), w)[2]
        par = fit.param.copy()
        iraf = raw.copy()
        # The fit is in the variances; an error in sigma is the variance's over 2 sigma.
        true = raw.astype(np.float64)
        for k in (3,) if function == "radgauss" else (3, 4):
            par[k] = f32(math.sqrt(abs(par[k])))
            iraf[k] = f32(math.sqrt(abs(iraf[k])))
            true[k] = true[k] / (2.0 * float(par[k])) if par[k] > 0 else math.nan
        good = f32(math.sqrt(int((w > 0).sum())))
        if good > 0:
            iraf = iraf / good
        if function == "elgauss":
            _turn(par, true)
            iraf[5] = np.fmod(f32(iraf[5] * f32(math.degrees(1.0))), f32(360.0))
            true[5] = math.degrees(true[5])
    ier = {nlfit.NO_DEG_FREEDOM: NPSF_TOO_SMALL, nlfit.SINGULAR: PSF_SINGULAR,
           nlfit.NOT_DONE: PSF_NOCONVERGE}.get(stat, OK)
    return ier, par, true, iraf, rejected


def _turn(par, errors) -> None:
    """The angle in degrees, in (-90, 90], of the larger sigma, which comes first."""
    rot = np.fmod(f32(par[5] * f32(math.degrees(1.0))), f32(360.0))
    if rot < 0:
        rot = f32(f32(360.0) + rot)
    if 90.0 < rot <= 270.0:
        rot = f32(rot - f32(180.0))
    elif 270.0 < rot <= 360.0:
        rot = f32(rot - f32(360.0))
    if par[4] > par[3]:
        rot = f32(rot - f32(90.0)) if rot > 0 else f32(rot + f32(90.0))
        par[3], par[4] = par[4], par[3]
        errors[3], errors[4] = errors[4], errors[3]
    par[5] = rot


def _moments(box, dpars, low, high):
    """apsfmoments, on the light above the lowest good pixel."""
    ny, nx = box.shape
    lowest, highest = max(box.min(), low), min(box.max(), high)
    pix = box.ravel()
    jj, ii = (a.ravel() for a in np.mgrid[1:ny + 1, 1:nx + 1])
    if dpars.emission:
        floor = lowest
        light, keep = pix - floor, pix <= highest
    else:
        floor = highest
        light, keep = floor - pix, pix >= lowest
    keep &= light > 0
    t = light[keep]
    i, j = ii[keep].astype(f32), jj[keep].astype(f32)
    total = _sum(t)
    if total == 0:
        return np.array([0, (1 + nx) / 2.0, (1 + ny) / 2.0, 0, 0, 0, floor], dtype=f32)
    x, y = f32(_sum(i * t) / total), f32(_sum(j * t) / total)
    varx = max(f32(0), f32(f32(_sum(i * i * t) / total) - f32(x * x)))
    vary = max(f32(0), f32(f32(_sum(j * j * t) / total) - f32(y * y)))
    r2 = f32(varx + vary)
    gyration = ellip = rot = f32(0)
    if r2 > 0:
        gyration = f32(math.sqrt(r2))
        varxy = f32(f32(_sum(i * j * t) / total) - f32(x * y))
        spread = f32(nlfit.square(f32(varx - vary)) + f32(f32(4.0) * nlfit.square(varxy)))
        ellip = f32(math.sqrt(spread) / float(r2))
        rot = f32(f32(f32(f32(0.5) * r2) * f32(f32(1.0) + ellip)) - vary)
        rot = f32(90.0) if rot == 0 else f32(math.degrees(math.atan(f32(varxy / rot))))
    return np.array([total, x, y, gyration, ellip, rot, floor], dtype=f32)


def fit(data, x: float, y: float, pars: PsfPars, dpars: apphot.DataPars) -> Fit:
    """apsffit: the model of the star at (x, y), counted from 1."""
    names = NAMES[pars.function]
    blank = dict.fromkeys(names, math.nan)
    x, y = f32(x), f32(y)
    ny, nx = data.shape
    half = int(max(f32(1.0), f32(f32(f32(pars.box) / f32(2.0)) * f32(dpars.scale))))
    lo_x, hi_x, lo_y, hi_y = x - half, x + half, y - half, y + half
    if (not np.isfinite(x + y) or pars.box <= 0
            or lo_x > nx or hi_x < 1 or lo_y > ny or hi_y < 1):
        return Fit(pars.function, NOPSFAREA, blank, dict(blank), dict(blank))
    c1, c2 = int(max(1.0, min(nx, lo_x)) + f32(0.5)), int(min(nx, max(1.0, hi_x)) + f32(0.5))
    l1, l2 = int(max(1.0, min(ny, lo_y)) + f32(0.5)), int(min(ny, max(1.0, hi_y)) + f32(0.5))
    box = np.asarray(data[l1 - 1:l2, c1 - 1:c2], dtype=f32)
    low = -MAX_REAL if dpars.datamin is None else f32(dpars.datamin)
    high = MAX_REAL if dpars.datamax is None else f32(dpars.datamax)
    if pars.function == "moments":
        ier, par, rejected = OK, _moments(box, dpars, low, high), 0
        true = np.full(len(names), np.nan)
        iraf = np.zeros(len(names), dtype=f32)
    else:
        ier, par, true, iraf, rejected = _gaussian(box, pars.function, pars, dpars, low, high)
    if ier == NPSF_TOO_SMALL:
        return Fit(pars.function, ier, blank, dict(blank), dict(blank), box.size)
    par[1] = f32(f32(par[1] + x) - f32(f32(x - f32(c1)) + f32(1.0)))
    par[2] = f32(f32(par[2] + y) - f32(f32(y - f32(l1)) + f32(1.0)))
    if ier == OK and min(box.shape) < 2 * half + 1:
        ier = OUTOFBOUNDS
    return Fit(pars.function, ier, *({n: float(v) for n, v in zip(names, values, strict=True)}
                                     for values in (par, true, iraf)), box.size, rejected)


# --------------------------------------------------------------- by the cursor


@dataclass
class Row:
    id: int
    lid: int
    xinit: float
    yinit: float
    fit: Fit
    #: What was asked of this fit, and what had changed since the row before.
    pars: PsfPars
    cards: list = field(default_factory=list)


class Session(photsession.Session):
    """fitpsf's keys (apfitpsf.x): phot's, with one thing to measure."""

    HELP = [("space", "fit the star at the cursor, written"), ("f", "the same, not written"),
            ("m", "move to the next star of the list"), ("n", "fit the next star"),
            ("l", "fit all the rest"), ("r", "rewind the list"), ("e", "the last errors"),
            ("q", "quit"), (":m N  :n N", "move to, fit star N"),
            (":name value", "set a parameter: :box 9, :function elgauss")]

    def __init__(self, data, dpars, pars: PsfPars, stars):
        super().__init__(data, dpars, None, None, [pars.box / 2.0], stars=stars, task="fitpsf")
        self.pars, self.fit = pars, None
        self.new_fit = True

    def _fit(self, x, y) -> None:
        self._init = (x, y)
        self.fit = fit(self.data, x, y, self.pars, self.dpars)
        self.new_fit = False

    def _write(self, lid: int) -> None:
        self.rows.append(Row(self.stid, lid, *self._init, self.fit,
                             PsfPars(**vars(self.pars)), self.pending_cards))
        self.pending_cards = []
        self.stid += 1

    def key(self, key: str, wx: float = 0.0, wy: float = 0.0) -> None:
        moved, wx, wy = self._moved(wx, wy)
        self.new_fit |= moved
        self.wx, self.wy = wx, wy
        if key == "q":
            self.done = True
        elif key == "e":
            bad = self.fit is not None and self.fit.ier
            self.messages.append(apphot.MESSAGES[self.fit.ier] if bad else "No errors")
        elif key == "r":
            self.ltid = 0
        elif key in ("m", "n"):
            self._next(self.ltid + 1, measure=key == "n")
        elif key == "l":
            for number in range(self.ltid + 1, len(self.stars) + 1):
                self._fit(*self.stars[number - 1])
                self._write(number)
            self.ltid = len(self.stars) + 1
        elif key in ("f", " "):
            if self.new_fit:
                self._fit(wx, wy)
            if key == " ":
                self._write(self.ltid if self.newlist else 0)
        else:
            self.messages.append("Unknown or ambiguous keystroke command")

    def _next(self, number: int, measure: bool) -> None:
        if not self._fetch(number):
            return
        self.new_fit = True
        if measure:
            self._fit(self.xlist, self.ylist)
            self._write(self.ltid)

    def colon(self, text: str) -> None:
        name, _, rest = text.strip().lstrip(":").strip().partition(" ")
        rest = rest.strip()
        if name in ("m", "n"):
            self._next(int(rest) if rest else self.ltid + 1, measure=name == "n")
        elif name == "show":
            values = {**vars(self.dpars), **vars(self.pars)}
            self.messages.append("  ".join(f"{k}={v}" for k, v in values.items()))
        elif name in {f.name for f in fields(PsfPars)}:
            if rest and name == "function" and rest not in FUNCTIONS:
                self.messages.append(f"function is one of {', '.join(FUNCTIONS)}")
                return
            if rest:
                setattr(self.pars, name, photsession._typed(rest, getattr(self.pars, name)))
                self.radii = [self.pars.box / 2.0]
                self.new_fit = True
                if self.stid > 1:
                    self.pending_cards.append((name, getattr(self.pars, name)))
            self.messages.append(f"{name} = {getattr(self.pars, name)}")
        elif self._data_parameter(name, rest):
            self.new_fit = True
        else:
            self.messages.append(f"Unknown or ambiguous colon command ':{name}'")

    def drawn(self, rows):
        """What the window shows of new rows: the shapes, and a line about each."""
        from . import display

        marks = [display.Marker(r.fit.values["x"], r.fit.values["y"], "circle",
                                r.fit.fwhm if r.fit.fwhm == r.fit.fwhm else self.radii[0],
                                label=str(r.id), colour="accent", tag="phot")
                 for r in rows if math.isfinite(r.fit.values["x"])]
        said = [f"{r.id}: " + "  ".join(f"{k}={v:.3f}" for k, v in r.fit.values.items())
                + ("" if r.fit.ier == OK else f"  ({apphot.MESSAGES[r.fit.ier]})")
                for r in rows]
        return marks, said
