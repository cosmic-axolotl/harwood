"""The psf task's computation: psf/dpfitpsf.x, dpaddstar.x, dppsubrast.x, dplocstar.x,
dppsfutil.x, dppwrtgrp.x (the neighbours) and dpmempsf.x's sizes.

The PSF stars are taken from the photometry list, by id (matchbyid) or by position;
each is checked for bad pixels within the fitting radius, then the analytic function
is fitted to all of them together (dp_fitana: positions and heights per star, the
function's parameters for all, one more parameter freed each time chi settles), and
what it leaves is averaged on a grid twice as fine as the pixels into the look-up
tables (dp_fitlt), one per term of the variation over the frame.

Like IRAF, the photometry list is reordered as it goes: the PSF stars are moved to
its head, in the order they were accepted, and their neighbours after them, group by
group -- the order the .psg file is written in.

Image coordinates are IRAF's, 1-based; pixel (x, y) is data[y-1, x-1].

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..jit import jit
from .numerics import invers, mvmul, pctile
from .profile import (
    FCTN_GAUSS,
    FCTN_LORENTZ,
    FCTN_MOFFAT15,
    FCTN_MOFFAT25,
    FCTN_PENNY1,
    FCTN_PENNY2,
    FUNCTIONS,
    bicubic,
    dp_profile,
    i_nint,
)

f32 = np.float32
INDEFR = f32(1.6e38)
MAX_REAL = f32(3.402823e38)
MAX_NPSFITER = 300
MAX_NFCTNPARS = 6


class PSFError(Exception):
    """dp_fitpsf's errmsg: why no PSF was made."""


@dataclass
class DaoPars:
    """The parameters the psf task reads from datapars and daopars, in pixels."""

    function: str = "gauss"            # a function, a comma list, or auto
    varorder: int = 0
    nclean: int = 0
    saturated: bool = False
    matchrad: float = 3.0              # scale units, as given
    psfrad: float = 11.0
    fitrad: float = 3.0
    scale: float = 1.0
    fwhmpsf: float = 2.5
    datamin: float | None = None
    datamax: float | None = None
    fexpand: bool = False
    readnoise: float = 0.0             # what the saturated stars' refit (peak's) reads
    epadu: float = 1.0
    flaterr: float = 0.75
    proferr: float = 5.0
    maxiter: int = 50

    def px(self, value) -> np.float32:
        return f32(f32(value) / f32(self.scale))


def funclist(text: str) -> list[str]:
    """dp_fctdecode: the known function names in `text`, in order (gauss if none)."""
    import re

    names = [t for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text or "")
             if t in FUNCTIONS]
    return names or ["gauss"]


def initial_pars(function: int, fwhmpsf: np.float32) -> tuple[int, np.ndarray]:
    """dp_reinit / dp_fitsetup: (number of fitted parameters, the starting values)."""
    half = f32(fwhmpsf / f32(2.0))
    p = np.zeros(MAX_NFCTNPARS, dtype=f32)
    p[0] = p[1] = half
    if function == FCTN_GAUSS:
        return 2, p
    if function == FCTN_MOFFAT25:
        p[3] = f32(2.5)
        return 3, p
    if function == FCTN_MOFFAT15:
        p[3] = f32(1.5)
        return 3, p
    if function == FCTN_PENNY1:
        p[2] = f32(0.75)
        return 4, p
    if function == FCTN_PENNY2:
        p[2] = f32(0.75)
        return 5, p
    if function == FCTN_LORENTZ:
        return 3, p
    raise PSFError("Unknown PSF function")


@dataclass
class PhotList:
    """The photometry list as dp_wgetapert reads it (DP_APSEL): parallel arrays that
    the psf task reorders in place. An undefined value is INDEFR, the number IRAF
    stores for it and computes with (a star at INDEF is far from every other)."""

    id: np.ndarray       # int
    x: np.ndarray        # float32
    y: np.ndarray
    mag: np.ndarray
    sky: np.ndarray

    def __len__(self) -> int:
        return len(self.id)

    def swap(self, a: int, b: int) -> None:
        """dp_5swap, 0-based."""
        for arr in (self.id, self.x, self.y, self.mag, self.sky):
            arr[a], arr[b] = arr[b], arr[a]


@dataclass
class PsfStars:
    """The PSF star list (DP_PSF): xcen, ycen, height, magnitude, saturation."""

    x: list = field(default_factory=list)
    y: list = field(default_factory=list)
    h: list = field(default_factory=list)
    mag: list = field(default_factory=list)
    sat: list = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.x)

    def swap(self, a: int, b: int) -> None:
        for arr in (self.x, self.y, self.h, self.mag, self.sat):
            arr[a], arr[b] = arr[b], arr[a]


@dataclass
class Result:
    """What dp_fitpsf leaves: the analytic function, the tables, and the record of
    the fit the header and the messages report."""

    function: str
    code: int
    npars: int                          # fitted, as IRAF counts them
    pars: np.ndarray
    height: np.float32
    psfmag: np.float32
    psfx: np.float32
    psfy: np.float32
    psfrad: np.float32                  # pixels, as the tables cover it
    lut: np.ndarray                     # [nexp, size, size] or empty
    nvltable: int
    nfextable: int
    sigana: np.float32
    tried: list = field(default_factory=list)   # (function, norm scatter or None)


# ------------------------------------------------------------------- kernels


@jit
def _xyhiter(psftype, params, rsq, img, lx, ly, nx, ny, x, y, sky, h, xclamp, yclamp,
             xold, yold):
    """dp_xyhiter: one Newton step in x, y and height for a PSF star."""
    junk = np.zeros(MAX_NFCTNPARS, dtype=np.float32)
    dhn = f32(0.0)
    dhd = f32(0.0)
    dxn = f32(0.0)
    dxd = f32(0.0)
    dyn = f32(0.0)
    dyd = f32(0.0)
    for j in range(1, ny + 1):
        dy = f32(f32((ly + j) - 1) - y)
        for i in range(1, nx + 1):
            dx = f32(f32((lx + i) - 1) - x)
            wt = f32(f32(f32(dx * dx) + f32(dy * dy)) / rsq)
            if wt >= f32(0.999998):
                continue
            p, dhdxc, dhdyc = dp_profile(psftype, dx, dy, params, junk, 0)
            dp = f32(f32(img[ly + j - 2, lx + i - 2] - f32(h * p)) - sky)
            dhdxc = f32(dhdxc * h)
            dhdyc = f32(dhdyc * h)
            wt = f32(f32(5.0) / f32(f32(5.0) + f32(wt / f32(f32(1.0) - wt))))
            prod = f32(wt * p)
            dhn = f32(dhn + f32(prod * dp))
            dhd = f32(dhd + f32(prod * p))
            prod = f32(wt * dhdxc)
            dxn = f32(dxn + f32(prod * dp))
            dxd = f32(dxd + f32(prod * dhdxc))
            prod = f32(wt * dhdyc)
            dyn = f32(dyn + f32(prod * dp))
            dyd = f32(dyd + f32(prod * dhdyc))
    h = f32(h + f32(dhn / dhd))
    dxn = f32(dxn / dxd)
    if f32(xold * dxn) < f32(0.0):
        xclamp = f32(f32(0.5) * xclamp)
    xold = dxn
    x = f32(x + f32(dxn / f32(f32(1.0) + f32(abs(dxn) / xclamp))))
    dyn = f32(dyn / dyd)
    if f32(yold * dyn) < f32(0.0):
        yclamp = f32(f32(0.5) * yclamp)
    yold = dyn
    y = f32(y + f32(dyn / f32(f32(1.0) + f32(abs(dyn) / yclamp))))
    return x, y, h, xclamp, yclamp, xold, yold


@jit
def _paccum(psftype, params, mpars, rsq, img, lx, ly, nx, ny, x, y, sky, h, it, c, v,
            temp, chi, sumwt):
    """dp_paccum: one star's part of the normal equations for the parameters."""
    pk, _, _ = dp_profile(psftype, f32(0.0), f32(0.0), params, temp, 0)
    peak = f32(h * pk)
    for j in range(1, ny + 1):
        dy = f32(f32((ly + j) - 1) - y)
        for i in range(1, nx + 1):
            dx = f32(f32((lx + i) - 1) - x)
            wt = f32(f32(f32(dx * dx) + f32(dy * dy)) / rsq)
            if wt >= f32(0.999998):
                continue
            p, _, _ = dp_profile(psftype, dx, dy, params, temp, 1)
            dp = f32(f32(img[ly + j - 2, lx + i - 2] - f32(h * p)) - sky)
            for k in range(mpars):
                temp[k] = f32(h * temp[k])
            r = f32(dp / peak)
            chi = f32(chi + f32(r * r))
            sumwt = f32(sumwt + f32(1.0))
            wt = f32(f32(5.0) / f32(f32(5.0) + f32(wt / f32(f32(1.0) - wt))))
            if it >= 4:
                wt = f32(wt / f32(f32(1.0) + abs(f32(f32(f32(20.0) * dp) / peak))))
            for k in range(mpars):
                v[k] = f32(v[k] + f32(f32(wt * dp) * temp[k]))
                for m in range(mpars):
                    c[m, k] = f32(c[m, k] + f32(f32(wt * temp[m]) * temp[k]))
    return chi, sumwt


@jit
def _dclean(data, nx, ny, lx, ly, x, y, fitrad, datamin, datamax):
    """dp_dclean: replace bad pixels outside the fitting radius by the mean of the good
    ones around them. A row closer than fitrad in y is never looked at (IRAF's test)."""
    nclean = 0
    while True:
        redo = False
        cleaned = 0
        frad2 = f32(fitrad * fitrad)
        for j in range(1, ny + 1):
            t = f32(f32((ly - 1) + j) - y)
            dy2 = f32(t * t)
            if dy2 < frad2:
                continue
            for i in range(1, nx + 1):
                v = data[j - 1, i - 1]
                if v >= datamin and v <= datamax:
                    continue
                t = f32(f32((lx - 1) + i) - x)
                dr2 = f32(dy2 + f32(t * t))
                if dr2 < frad2:
                    continue
                sumd = f32(0.0)
                sumn = f32(0.0)
                for m in range(max(1, j - 1), min(ny, j + 2) + 1):
                    for k in range(max(1, i - 1), min(nx, i + 2) + 1):
                        w = data[m - 1, k - 1]
                        if w < datamin or w > datamax:
                            continue
                        sumd = f32(sumd + w)
                        sumn = f32(sumn + f32(1.0))
                if sumn < f32(2.5):
                    redo = True
                else:
                    nclean += 1
                    cleaned += 1
                    data[j - 1, i - 1] = f32(sumd / sumn)
        # IRAF repeats until nothing is left to redo, and so never stops when a bad
        # pixel has fewer than three good neighbours and none can be cleaned: here a
        # pass that cleans nothing ends it.
        if not redo or cleaned == 0:
            return nclean


@jit
def _resana(ncols, nrows, psftype, params, data, nx, ny, lx, ly, xs, ys, skys, hs, valid,
            nstar, psfstar, psfrad, fitrad, maxgdata):
    """dp_resana: subtract every PSF star's analytic fit from the subraster; the rms of
    what is left of star `psfstar` (0-based) within fitrad, over its central height."""
    junk = np.zeros(MAX_NFCTNPARS, dtype=np.float32)
    frad2 = f32(fitrad * fitrad)
    rx = lx + nx - 1
    ry = ly + ny - 1
    resid = f32(0.0)
    nresid = 0
    for istar in range(nstar):
        if not valid[istar]:
            continue
        x1 = int(f32(xs[istar] - psfrad)) - 2
        x2 = int(f32(xs[istar] + psfrad)) + 3
        y1 = int(f32(ys[istar] - psfrad)) - 2
        y2 = int(f32(ys[istar] + psfrad)) + 3
        if x1 > ncols or x2 < 1 or y1 > nrows or y2 < 1:
            continue
        x1 = max(1, x1)
        x2 = min(ncols, x2)
        y1 = max(1, y1)
        y2 = min(nrows, y2)
        if x2 < lx or y2 < ly or x1 > rx or y1 > ry:
            continue
        if x1 < lx:
            x1 = lx
        if x2 > rx:
            x2 = rx
        if y1 < ly:
            y1 = ly
        if y2 > ry:
            y2 = ry
        for j in range(y1 - ly + 1, y2 - ly + 2):
            dy = f32(f32((ly - 1) + j) - ys[istar])
            dy2 = f32(dy * dy)
            for i in range(x1 - lx + 1, x2 - lx + 2):
                if data[j - 1, i - 1] > maxgdata:
                    continue
                dx = f32(f32((lx - 1) + i) - xs[istar])
                p, _, _ = dp_profile(psftype, dx, dy, params, junk, 0)
                data[j - 1, i - 1] = f32(data[j - 1, i - 1] - f32(hs[istar] * p))
                if istar != psfstar:
                    continue
                dr2 = f32(dy2 + f32(dx * dx))
                if dr2 >= frad2:
                    continue
                t = f32(data[j - 1, i - 1] - skys[istar])
                resid = f32(resid + f32(t * t))
                nresid += 1
    if nresid <= 0:
        return f32(0.0), nresid
    p0, _, _ = dp_profile(psftype, f32(0.0), f32(0.0), params, junk, 0)
    resid = f32(math.sqrt(np.float64(f32(resid / f32(nresid))))
                / np.float64(f32(hs[psfstar] * p0)))
    return resid, nresid


@jit
def _eaccum(x, y, xmid, ymid, junk, nvexp, nfexp):
    """dp_eaccum: the expansion vector of one star."""
    if nvexp == 1:
        junk[0] = f32(1.0)
    elif nvexp == 3 or nvexp == 6:
        junk[0] = f32(1.0)
        junk[1] = f32(f32(f32(x - f32(1.0)) / xmid) - f32(1.0))
        junk[2] = f32(f32(f32(y - f32(1.0)) / ymid) - f32(1.0))
        if nvexp == 6:
            junk[3] = f32(f32(f32(1.5) * f32(junk[1] * junk[1])) - f32(0.5))
            junk[4] = f32(junk[1] * junk[2])
            junk[5] = f32(f32(f32(1.5) * f32(junk[2] * junk[2])) - f32(0.5))
    if nfexp > 0:
        j = nvexp
        junk[j] = f32(f32(2.0) * f32(x - f32(i_nint(x))))
        j += 1
        junk[j] = f32(f32(2.0) * f32(y - f32(i_nint(y))))
        j += 1
        junk[j] = f32(f32(f32(1.5) * f32(junk[j - 2] * junk[j - 2])) - f32(0.5))
        j += 1
        junk[j] = f32(junk[j - 3] * junk[j - 2])
        j += 1
        junk[j] = f32(f32(f32(1.5) * f32(junk[j - 3] * junk[j - 3])) - f32(0.5))


@jit
def _ltinterp(data, nx, ny, lx, ly, x, y, sky, hratio, weight, sumn, sumw, sumsq, sig,
              old, temp, psflut, nexp, nxlut, maxgdata, it, niter):
    """dp_ltinterp: one star's residuals, interpolated onto the table grid, added in.
    Tables are held [k, j, i] (IRAF's psflut[k, i, j])."""
    cube = data.reshape((1, ny, nx))
    middle = (nxlut + 1) // 2
    midsq = middle * middle
    for j in range(1, nxlut + 1):
        jysq = (j - middle) * (j - middle)
        if jysq > midsq:
            continue
        jy = f32(f32(y + f32(f32(j - (nxlut + 1) // 2) / f32(2.0))) - f32(ly - 1))
        ky = int(jy)
        if ky < 2 or (ky + 2) > ny:
            continue
        dy = f32(jy - f32(ky))
        for i in range(1, nxlut + 1):
            irsq = jysq + (i - middle) * (i - middle)
            if irsq > midsq:
                continue
            ix = f32(f32(x + f32(f32(i - (nxlut + 1) // 2) / f32(2.0))) - f32(lx - 1))
            kx = int(ix)
            if kx < 2 or (kx + 2) > nx:
                continue
            omit = False
            for jj in range(ky - 1, ky + 3):
                for ii in range(kx - 1, kx + 3):
                    if data[jj - 1, ii - 1] > maxgdata:
                        omit = True
            if omit:
                continue
            dx = f32(ix - f32(kx))
            val, _, _ = bicubic(cube, 0, kx - 2, ky - 2, dx, dy)
            diff = f32(f32(val - sky) / hratio)
            if it == 1 or sig[j - 1, i - 1] <= f32(0.0):
                wt = f32(1.0)
            else:
                oldsum = f32(0.0)
                for k in range(nexp):
                    oldsum = f32(oldsum + f32(old[k, j - 1, i - 1] * temp[k]))
                if (it - 1) <= max(3, (niter - 1) // 2):
                    wt = f32(f32(1.0) / f32(f32(1.0) + f32(abs(f32(diff - oldsum))
                                                           / sig[j - 1, i - 1])))
                else:
                    t = f32(f32(diff - oldsum) / sig[j - 1, i - 1])
                    wt = f32(f32(1.0) / f32(f32(1.0) + f32(t * t)))
            wt = f32(wt * weight)
            sumn[j - 1, i - 1] = f32(sumn[j - 1, i - 1] + f32(1.0))
            sumw[j - 1, i - 1] = wt
            sumsq[j - 1, i - 1] = f32(sumsq[j - 1, i - 1] + abs(diff))
            psflut[0, j - 1, i - 1] = f32(psflut[0, j - 1, i - 1] + f32(wt * diff))
            if nexp <= 1:
                continue
            for k in range(1, nexp):
                psflut[k, j - 1, i - 1] = f32(psflut[k, j - 1, i - 1]
                                              + f32(f32(temp[k] * wt) * diff))


@jit
def _ltcompute(xs, ys, npsf, xmid, ymid, sumn, sumw, psflut, nexp, nxlut, nvexp, nfexp):
    """dp_ltcompute: at each table point, solve for the terms from the stars' weighted
    sums. Returns False where a point has fewer stars than terms."""
    c = np.zeros((nexp, nexp), dtype=np.float32)
    junk = np.zeros(11, dtype=np.float32)
    v = np.zeros(nexp, dtype=np.float32)
    rhs = np.zeros(nexp, dtype=np.float32)
    middle = (nxlut + 1) // 2
    midsq = middle * middle
    for j in range(1, nxlut + 1):
        jysq = (j - middle) * (j - middle)
        if jysq > midsq:
            continue
        for i in range(1, nxlut + 1):
            irsq = (i - middle) * (i - middle) + jysq
            if irsq > midsq:
                continue
            if i_nint(sumn[j - 1, i - 1]) < nexp:
                return False
            for k in range(nexp):
                for m in range(nexp):
                    c[k, m] = f32(0.0)
            for istar in range(npsf):
                weight = sumw[istar, j - 1, i - 1]
                if weight <= f32(0.0):
                    continue
                _eaccum(xs[istar], ys[istar], xmid, ymid, junk, nvexp, nfexp)
                for k in range(nexp):
                    for m in range(nexp):
                        c[k, m] = f32(c[k, m] + f32(f32(weight * junk[k]) * junk[m]))
            invers(c, nexp)
            for k in range(nexp):
                rhs[k] = psflut[k, j - 1, i - 1]
            mvmul(c, nexp, rhs, v)
            for k in range(nexp):
                psflut[k, j - 1, i - 1] = v[k]
    return True


@jit
def _stdcompute(sumn, sumsq, sigma, n, nexp):
    for j in range(n):
        for i in range(n):
            if sumn[j, i] <= f32(nexp):
                sigma[j, i] = f32(0.0)
            else:
                sigma[j, i] = f32(np.float64(f32(f32(1.2533) * sumsq[j, i]))
                                  / math.sqrt(np.float64(f32(sumn[j, i] * f32(
                                      sumn[j, i] - f32(nexp))))))


@jit
def _pconst(psftype, params, hpsf1, ana, nxlut):
    junk = np.zeros(MAX_NFCTNPARS, dtype=np.float32)
    middle = (nxlut + 1) // 2
    midsq = middle * middle
    for j in range(1, nxlut + 1):
        dj2 = (j - middle) * (j - middle)
        if dj2 > midsq:
            continue
        dy = f32(f32(j - middle) / f32(2.0))
        for i in range(1, nxlut + 1):
            dr2 = (i - middle) * (i - middle) + dj2
            if dr2 > midsq:
                continue
            dx = f32(f32(i - middle) / f32(2.0))
            p, _, _ = dp_profile(psftype, dx, dy, params, junk, 0)
            ana[j - 1, i - 1] = f32(hpsf1 * p)


@jit
def _pnorm(ana, pixels, nxlut):
    """dp_pnorm: make the rim of the constant part median zero; its volume."""
    middle = (nxlut + 1) // 2
    midsq = middle * middle
    edgesq = (middle - 2) * (middle - 2)
    npts = 0
    for j in range(1, nxlut + 1):
        dj2 = (j - middle) * (j - middle)
        if dj2 > midsq:
            continue
        for i in range(1, nxlut + 1):
            dr2 = (i - middle) * (i - middle) + dj2
            if dr2 > midsq or dr2 < edgesq:
                continue
            pixels[npts] = ana[j - 1, i - 1]
            npts += 1
    median = pctile(pixels, npts, (npts + 1) // 2)
    vol = 0.0
    for j in range(1, nxlut + 1):
        dj2 = (j - middle) * (j - middle)
        if dj2 > midsq:
            continue
        for i in range(1, nxlut + 1):
            dr2 = (i - middle) * (i - middle) + dj2
            if dr2 > midsq:
                continue
            ana[j - 1, i - 1] = f32(ana[j - 1, i - 1] - median)
            vol += np.float64(ana[j - 1, i - 1])
    return vol


@jit
def _ltnorm(ana, v, psflut, pixels, nexp, nxlut, volume):
    """dp_ltnorm: rims of the higher tables median zero, their volumes zero, what is
    taken from them added to the constant table at the mean position."""
    middle = (nxlut + 1) // 2
    midsq = middle * middle
    edgesq = (middle - 2) * (middle - 2)
    for k in range(1, nexp):
        npts = 0
        for j in range(1, nxlut + 1):
            dj2 = (j - middle) * (j - middle)
            if dj2 > midsq:
                continue
            for i in range(1, nxlut + 1):
                dr2 = (i - middle) * (i - middle) + dj2
                if dr2 > midsq or dr2 < edgesq:
                    continue
                pixels[npts] = psflut[k, j - 1, i - 1]
                npts += 1
        median = pctile(pixels, npts, (npts + 1) // 2)
        dmedian = f32(v[k] * median)
        for j in range(1, nxlut + 1):
            dj2 = (j - middle) * (j - middle)
            if dj2 > midsq:
                continue
            for i in range(1, nxlut + 1):
                dr2 = (i - middle) * (i - middle) + dj2
                if dr2 > midsq:
                    continue
                psflut[k, j - 1, i - 1] = f32(psflut[k, j - 1, i - 1] - median)
                psflut[0, j - 1, i - 1] = f32(psflut[0, j - 1, i - 1] + dmedian)
    for k in range(1, nexp):
        s = 0.0
        for j in range(1, nxlut + 1):
            dj2 = (j - middle) * (j - middle)
            if dj2 > midsq:
                continue
            for i in range(1, nxlut + 1):
                dr2 = (i - middle) * (i - middle) + dj2
                if dr2 > midsq:
                    continue
                s += np.float64(psflut[k, j - 1, i - 1])
        median = f32(s / volume)
        dmedian = f32(v[k] * median)
        for j in range(1, nxlut + 1):
            dj2 = (j - middle) * (j - middle)
            if dj2 > midsq:
                continue
            for i in range(1, nxlut + 1):
                dr2 = (i - middle) * (i - middle) + dj2
                if dr2 > midsq:
                    continue
                psflut[k, j - 1, i - 1] = f32(psflut[k, j - 1, i - 1]
                                              - f32(median * ana[j - 1, i - 1]))
                psflut[0, j - 1, i - 1] = f32(psflut[0, j - 1, i - 1]
                                              + f32(dmedian * ana[j - 1, i - 1]))


# ------------------------------------------------------------------ the task


def subrast_bounds(ncols, nrows, xcen, ycen, radius):
    """dp_subrast / dp_lsubrast: the box of a star, 1-based inclusive; None if off."""
    x1 = int(f32(f32(xcen) - f32(radius))) - 2
    x2 = int(f32(f32(xcen) + f32(radius))) + 3
    y1 = int(f32(f32(ycen) - f32(radius))) - 2
    y2 = int(f32(f32(ycen) + f32(radius))) + 3
    if x1 > ncols or x2 < 1 or y1 > nrows or y2 < 1:
        return None
    return max(1, x1), min(ncols, x2), max(1, y1), min(nrows, y2)


class PsfBuilder:
    """The psf task's state for one image: the photometry list, the PSF stars, the
    parameters, and the messages IRAF prints with verbose on."""

    def __init__(self, image: np.ndarray, phot: PhotList, pars: DaoPars):
        self.img = np.ascontiguousarray(image, dtype=f32)
        self.nrows, self.ncols = self.img.shape
        self.ap = phot
        self.pars = pars
        self.stars = PsfStars()
        self.messages: list[str] = []
        self.satmessages = []
        self.psfrad = pars.px(pars.psfrad)
        self.fitrad = pars.px(pars.fitrad)
        self.matchrad = pars.px(pars.matchrad)
        self.fwhmpsf = pars.px(pars.fwhmpsf)
        names = funclist(pars.function)
        self.funclist = names
        first = "gauss" if names[0] == "auto" else names[0]
        self.function = FUNCTIONS.index(first) + 1
        self.npars, self.params = initial_pars(self.function, self.fwhmpsf)
        self.logood = -MAX_REAL if pars.datamin is None else f32(pars.datamin)
        self.higood = MAX_REAL if pars.datamax is None else f32(pars.datamax)
        self.psigana = f32(0.0)
        self.psumana = f32(0.0)
        self.tried: list = []

    def sync(self) -> None:
        """Read the parameters again, as IRAF's routines read them from the daophot
        structure at each call: after a colon command changed one."""
        pars = self.pars
        self.psfrad = pars.px(pars.psfrad)
        self.fitrad = pars.px(pars.fitrad)
        self.matchrad = pars.px(pars.matchrad)
        self.fwhmpsf = pars.px(pars.fwhmpsf)
        self.funclist = funclist(pars.function)
        self.logood = -MAX_REAL if pars.datamin is None else f32(pars.datamin)
        self.higood = MAX_REAL if pars.datamax is None else f32(pars.datamax)

    #: dp_fsaturated's lines, which IRAF prints after the analytic fit's.
    satmessages: list

    def say(self, text: str) -> None:
        self.messages.append(text)

    # --------------------------------------------------- choosing the stars

    def _edge(self, x, y) -> bool:
        fitrad = self.fitrad
        return (int(f32(x - fitrad)) < 0 or int(f32(x + fitrad)) > self.ncols
                or int(f32(y - fitrad)) < 0 or int(f32(y + fitrad)) > self.nrows)

    def _idstar(self, idnum):
        """dp_idstar: (index 1-based, or 0 / -index), and the star's record."""
        for i in range(len(self.ap)):
            if int(self.ap.id[i]) != idnum:
                continue
            x, y = self.ap.x[i], self.ap.y[i]
            if x == INDEFR or y == INDEFR:
                return 0, i
            return (-(i + 1) if self._edge(x, y) else i + 1), i
        return 0, None

    def _locstar(self, x, y):
        """dp_locstar: the first star within matchrad of (x, y)."""
        crit = f32(self.matchrad * self.matchrad)
        x, y = f32(x), f32(y)
        for i in range(len(self.ap)):
            ax, ay = self.ap.x[i], self.ap.y[i]
            if ax == INDEFR or ay == INDEFR:
                continue
            dx, dy = f32(ax - x), f32(ay - y)
            if f32(f32(dx * dx) + f32(dy * dy)) <= crit:
                return (-(i + 1) if self._edge(ax, ay) else i + 1), i
        return 0, None

    def _chksr(self, x, y, sub, x1, y1):
        """dp_chksr: data range within psfrad; refuse low bad pixels within fitrad."""
        pradsq = f32(self.psfrad * self.psfrad)
        fradsq = f32(self.fitrad * self.fitrad)
        dmin, dmax, gmax = MAX_REAL, -MAX_REAL, -MAX_REAL
        saturated = False
        ydim, xdim = sub.shape
        for j in range(1, ydim + 1):
            t = f32(y - f32(y1 + j - 1))
            dy2 = f32(t * t)
            if dy2 > pradsq:
                continue
            for i in range(1, xdim + 1):
                t = f32(x - f32(x1 + i - 1))
                r2 = f32(f32(t * t) + dy2)
                if r2 > pradsq:
                    continue
                v = sub[j - 1, i - 1]
                if v < dmin:
                    dmin = v
                if v > dmax:
                    dmax = v
                if v < self.logood or v > self.higood:
                    if r2 <= fradsq:
                        if v < self.logood:
                            return None
                        saturated = True
                elif v > gmax:
                    gmax = v
        return dmin, dmax, gmax, saturated

    def addstar(self, x, y, mag, idnum) -> bool:
        """dp_addstar: make the star (by id, or the one at x, y with idnum 0) the next
        PSF star, if it is fit to be one."""
        if idnum == 0 and (x < 1.0 or x > self.ncols or y < 1.0 or y > self.nrows):
            self.say(f"Star at {_g(x)},{_g(y)} is outside the image")
            return False
        if idnum == 0:
            starnum, i = self._locstar(x, y)
        else:
            starnum, i = self._idstar(idnum)
        cur_id = int(self.ap.id[i]) if i is not None else 0
        if starnum == 0:
            if idnum > 0:
                self.say(f"Star {idnum} not found in the photometry file")
            else:
                self.say(f"Star at {_g(x)},{_g(y)}  not found in the photometry file")
            return False
        if starnum < 0:
            self.say(f"Star {cur_id} is too near the edge of the image")
            return False
        if starnum <= len(self.stars):
            self.say(f"Star {cur_id} is already a PSF star")
            return False
        cx, cy, csky = self.ap.x[i], self.ap.y[i], self.ap.sky[i]
        if csky == INDEFR:
            self.say(f"Star {cur_id} has an undefined sky value")
            return False
        box = subrast_bounds(self.ncols, self.nrows, cx, cy, self.psfrad)
        checked = None
        if box is not None:
            x1, x2, y1, y2 = box
            checked = self._chksr(cx, cy, self.img[y1 - 1:y2, x1 - 1:x2], x1, y1)
        if checked is None:
            self.say(f"Star {cur_id} has low bad pixels inside fitrad")
            return False
        dmin, dmax, gmax, saturated = checked
        if saturated and not self.pars.saturated:
            self.say(f"Star {cur_id} has high bad pixels inside fitrad")
            return False
        if saturated:
            self.say(f"Warning: Star {cur_id} contains high bad pixels inside fitrad")
        elif dmin < self.logood or dmax > self.higood:
            self.say(f"Warning: Star {cur_id} contains bad pixels outside fitrad")
        n = len(self.stars)
        self.ap.swap(starnum - 1, n)
        # dp_xyhpsf: the starting height from the brightest good pixel.
        junk = np.zeros(MAX_NFCTNPARS, dtype=f32)
        p0, _, _ = dp_profile(self.function, f32(0.0), f32(0.0), self.params, junk, 0)
        self.stars.x.append(self.ap.x[n])
        self.stars.y.append(self.ap.y[n])
        self.stars.h.append(INDEFR if saturated else f32(f32(gmax - self.ap.sky[n]) / p0))
        self.stars.mag.append(INDEFR if mag is None else f32(mag))
        self.stars.sat.append(saturated)
        self.say(f"Star {cur_id} has been added to the PSF star list")
        self.say("\tX: %7.2f Y: %7.2f  Mag: %7.3f  Dmin: %s  Dmax: %s" % (  # noqa: UP031
            self.ap.x[n], self.ap.y[n], self.ap.mag[n], _g(dmin), _g(dmax)))
        return True

    # ------------------------------------------------------- the analytic fit

    def _swap10(self, a, b):
        self.ap.swap(a, b)
        self.stars.swap(a, b)

    def _fitana(self, xs, ys, hs, sats):
        """dp_fitana on copies of the star arrays; True when it converged."""
        n = len(xs)
        npars = self.npars
        params = self.params
        mpar = 2
        oldchi = f32(0.0)
        fitrad = self.fitrad
        rsq = f32(fitrad * fitrad)
        clamp = np.full(npars, f32(0.5), dtype=f32)
        clamp[0] = clamp[1] = f32(2.0)
        z = np.zeros(npars, dtype=f32)
        old = np.zeros(npars, dtype=f32)
        xold = np.zeros(n, dtype=f32)
        yold = np.zeros(n, dtype=f32)
        xclamp = np.ones(n, dtype=f32)
        yclamp = np.ones(n, dtype=f32)
        temp = np.zeros(MAX_NFCTNPARS, dtype=f32)
        for niter in range(1, MAX_NPSFITER + 1):
            v = np.zeros(npars, dtype=f32)
            c = np.zeros((npars, npars), dtype=f32)
            chi = f32(0.0)
            sumwt = f32(0.0)
            for s in range(n):
                if sats[s]:
                    continue
                lx = int(f32(xs[s] - fitrad)) + 1
                ly = int(f32(ys[s] - fitrad)) + 1
                nx = (int(f32(xs[s] + fitrad)) - lx) + 1
                ny = (int(f32(ys[s] + fitrad)) - ly) + 1
                if lx > self.ncols or ly > self.nrows or lx + nx - 1 < 1 or ly + ny - 1 < 1:
                    self.say(f"Star {int(self.ap.id[s])} is outside the image")
                    continue
                if lx < 1 or ly < 1 or lx + nx - 1 > self.ncols or ly + ny - 1 > self.nrows:
                    self.say(f"Star {int(self.ap.id[s])} is too near the edge of the image")
                    continue
                (xs[s], ys[s], hs[s], xclamp[s], yclamp[s], xold[s], yold[s]) = _xyhiter(
                    self.function, params, rsq, self.img, lx, ly, nx, ny, xs[s], ys[s],
                    self.ap.sky[s], hs[s], xclamp[s], yclamp[s], xold[s], yold[s])
                chi, sumwt = _paccum(self.function, params, mpar, rsq, self.img, lx, ly,
                                     nx, ny, xs[s], ys[s], self.ap.sky[s], hs[s], niter,
                                     c, v, temp, chi, sumwt)
            invers(c, mpar)
            mvmul(c, mpar, v, z)
            for i in range(mpar):
                clamp[i] = f32((f32(0.5) if f32(z[i] * old[i]) < f32(0.0) else f32(1.1))
                               * clamp[i])
            old[:mpar] = z[:mpar]
            z[:mpar] = (z[:mpar] * clamp[:mpar]).astype(f32)
            for i in (0, 1):
                lim = f32(f32(0.1) * params[i])
                z[i] = max(f32(-lim), min(lim, z[i]))
            params[:mpar] = (params[:mpar] + z[:mpar]).astype(f32)
            sumfree = f32(sumwt - f32(mpar + 3 * n))
            if sumfree > f32(0.0) and chi >= f32(0.0):
                sig = f32(math.sqrt(float(f32(chi / sumfree))))
            else:
                sig = f32(9.999)
            self.psigana, self.psumana = sig, sumwt
            if mpar == npars:
                if abs(f32(f32(oldchi / sig) - f32(1.0))) < f32(1.0e-5):
                    return True
                oldchi = sig
            else:
                if abs(f32(f32(oldchi / sig) - f32(1.0))) < f32(1.0e-3):
                    mpar += 1
                    oldchi = f32(0.0)
                else:
                    oldchi = sig
        return False

    def _finish_ana(self, xs, ys, hs):
        """What dp_fitana sets on success."""
        self.height = hs[0]
        m = self.stars.mag[0]
        self.psfmag = self.ap.mag[0] if m == INDEFR else m
        self.psfx = f32(f32(self.ncols - 1) / f32(2.0))
        self.psfy = f32(f32(self.nrows - 1) / f32(2.0))

    def fit(self) -> Result:
        """dp_fitpsf: the analytic function, then the tables."""
        n = len(self.stars)
        if n <= 0:
            raise PSFError("The PSF star list is empty")
        first = next((i for i in range(n) if not self.stars.sat[i]), None)
        if first is None:
            raise PSFError("There are no unsaturated PSF stars")
        if first > 0:
            self._swap10(0, first)
        names = self.funclist
        tried = self.tried = []
        if len(names) > 1 or names[0] == "auto":
            if names[0] == "auto":
                names = list(FUNCTIONS[:6])
            self._ifitana(names, tried)
        else:
            self.function = FUNCTIONS.index(names[0]) + 1
            self.npars, self.params = initial_pars(self.function, self.fwhmpsf)
            xs = np.array(self.stars.x, dtype=f32)
            ys = np.array(self.stars.y, dtype=f32)
            hs = np.array(self.stars.h, dtype=f32)
            if not self._fitana(xs, ys, hs, list(self.stars.sat)):
                raise PSFError("Analytic function solution failed to converge")
            self.stars.x, self.stars.y, self.stars.h = list(xs), list(ys), list(hs)
            self._finish_ana(xs, ys, hs)
            tried.append((names[0], self.psigana))
        lut = self._fitlt()
        return Result(FUNCTIONS[self.function - 1], self.function, self.npars,
                      self.params.copy(), self.height, self.psfmag, self.psfx, self.psfy,
                      self.psfrad, lut, self.nvl, self.nfe, self.psigana, tried)

    def _ifitana(self, names, tried):
        """dp_ifitana: fit each function from the same start; keep the best."""
        n = len(self.stars)
        ix = np.array(self.stars.x, dtype=f32)
        iy = np.array(self.stars.y, dtype=f32)
        ih = np.array(self.stars.h, dtype=f32)
        isat = list(self.stars.sat)
        junk = np.zeros(MAX_NFCTNPARS, dtype=f32)
        ofactor, _, _ = dp_profile(self.function, f32(0.0), f32(0.0), self.params, junk, 0)
        best = None
        osig = MAX_REAL
        for k, name in enumerate(names):
            self.function = FUNCTIONS.index(name) + 1
            self.npars, self.params = initial_pars(self.function, self.fwhmpsf)
            xs, ys = ix.copy(), iy.copy()
            if k == 0:
                hs = ih.copy()
            else:
                p0, _, _ = dp_profile(self.function, f32(0.0), f32(0.0), self.params, junk,
                                      0)
                factor = f32(ofactor / p0)
                hs = (ih * factor).astype(f32)
            if not self._fitana(xs, ys, hs, isat):
                tried.append((name, None))
                continue
            tried.append((name, self.psigana))
            if self.psigana < osig:
                osig = self.psigana
                best = (self.function, self.npars, self.params.copy(), xs, ys, hs,
                        self.psumana)
                self._finish_ana(xs, ys, hs)
                best = best + (self.height, self.psfmag, self.psfx, self.psfy)
        if best is None:
            raise PSFError("Analytic function solution failed to converge")
        (self.function, self.npars, self.params, xs, ys, hs, self.psumana, self.height,
         self.psfmag, self.psfx, self.psfy) = best
        self.psigana = osig
        self.stars.x, self.stars.y, self.stars.h = list(xs), list(ys), list(hs)
        self.stars.sat = isat[:n]

    # ------------------------------------------------------------ the tables

    def _fitlt(self) -> np.ndarray:
        """dp_fitlt: the tables from the unsaturated stars; then, with saturated = yes,
        the saturated ones fitted with that PSF (dp_fsaturated) and the tables made again
        with them, at half weight."""
        self.nvl = {-1: 0, 0: 1, 1: 3, 2: 6}[self.pars.varorder]
        self.nfe = 5 if self.pars.fexpand else 0
        nexp = self.nvl + self.nfe
        if nexp <= 0:
            return np.zeros((0, 0, 0), dtype=f32)
        n = len(self.stars)
        if n < nexp:
            raise PSFError("Too few stars to compute PSF lookup tables")
        nunsat = n - sum(1 for s in self.stars.sat if s)
        if nunsat < nexp:
            raise PSFError("Too few stars to compute PSF lookup tables")
        for i in range(n):
            if self.stars.sat[i]:
                self.stars.h[i] = INDEFR
        # dp_tmempsf: the table size, and the radius it covers.
        size = 2 * (i_nint(f32(f32(2.0) * self.psfrad)) + 1) + 1
        self.psfrad = f32(f32(f32(f32(size - 1) / f32(2.0)) - f32(1.0)) / f32(2.0))
        datamin, datamax = self.logood, self.higood
        sumfree = f32(math.sqrt(float(f32(self.psumana / f32(self.psumana - f32(
            f32(nexp) + f32(f32(3.0) * f32(n))))))))
        xs = np.array(self.stars.x, dtype=f32)
        ys = np.array(self.stars.y, dtype=f32)
        valid = np.array([h != INDEFR for h in self.stars.h])
        hs_iraf = np.array(self.stars.h, dtype=f32)
        skys = np.asarray(self.ap.sky[:n], dtype=f32)
        sumw = np.zeros((n, size, size), dtype=f32)
        weights = np.zeros(n, dtype=f32)
        pconst = np.zeros((size, size), dtype=f32)
        sigma = np.zeros((size, size), dtype=f32)
        oldlut = np.zeros((nexp, size, size), dtype=f32)
        temp = np.zeros(11, dtype=f32)
        if nexp > 1:
            _pconst(self.function, self.params, hs_iraf[0], pconst, size)
        niter = self.pars.nclean + 1
        fit_saturated = self.pars.saturated
        while True:
            lut = self._fitlt_pass(niter, nunsat, nexp, n, size, xs, ys, valid, hs_iraf, skys,
                                   sumw, weights, pconst, sigma, oldlut, temp, sumfree,
                                   datamin, datamax)
            oldlut = lut.copy()
            if not fit_saturated:
                break
            fit_saturated = False
            nfit = self._fsaturated(oldlut, nexp, size, xs, ys, hs_iraf, valid, skys)
            if nfit <= 0:
                break
            nunsat += nfit
            if nexp > 1:
                pconst += oldlut[0]
        self.stars.x[:] = [f32(v) for v in xs]
        self.stars.y[:] = [f32(v) for v in ys]
        self.size = size
        return lut

    def _fitlt_pass(self, niter, nunsat, nexp, n, size, xs, ys, valid, hs_iraf, skys, sumw,
                    weights, pconst, sigma, oldlut, temp, sumfree, datamin, datamax):
        """From dp_fitlt's fitsaturated_ label to the copy of the PSF."""
        for it in range(1, niter + 1):
            sumn = np.zeros((size, size), dtype=f32)
            sumsq = np.zeros((size, size), dtype=f32)
            lut = np.zeros((nexp, size, size), dtype=f32)
            for s in range(n):
                sumw[s] = 0
                if not valid[s]:
                    continue
                box = subrast_bounds(self.ncols, self.nrows, xs[s], ys[s], self.psfrad)
                if box is None:
                    self.say(f"Star {int(self.ap.id[s])} is outside the image")
                    continue
                lx, mx, ly, my = box
                data = self.img[ly - 1:my, lx - 1:mx].copy()
                nx, ny = mx - lx + 1, my - ly + 1
                _dclean(data, nx, ny, lx, ly, xs[s], ys[s], self.fitrad, datamin, datamax)
                resid, _ = _resana(self.ncols, self.nrows, self.function, self.params, data,
                                   nx, ny, lx, ly, xs, ys, skys, hs_iraf, valid, n, s,
                                   self.psfrad, self.fitrad, datamax)
                if not valid[s] or hs_iraf[s] <= f32(0.0):
                    weights[s] = f32(0.0)
                elif self.stars.sat[s]:
                    weights[s] = f32(f32(f32(0.5) * hs_iraf[s]) / hs_iraf[0])
                else:
                    w = f32(f32(resid * sumfree) / self.psigana)
                    w = f32(f32(1.0) / f32(f32(1.0) + f32(f32(w / f32(2.0)) ** 2)))
                    weights[s] = f32(f32(hs_iraf[s] / hs_iraf[0]) * w)
                _eaccum(xs[s], ys[s], self.psfx, self.psfy, temp, self.nvl, self.nfe)
                _ltinterp(data, nx, ny, lx, ly, xs[s], ys[s], skys[s],
                          f32(hs_iraf[s] / hs_iraf[0]), weights[s], sumn, sumw[s], sumsq,
                          sigma, oldlut, temp, lut, nexp, size, datamax, it, niter)
            if not _ltcompute(xs, ys, n, self.psfx, self.psfy, sumn, sumw, lut, nexp, size,
                              self.nvl, self.nfe):
                raise PSFError("Too few stars to compute PSF lookup tables")
            if it < niter:
                if nunsat <= nexp:
                    break
                oldlut = lut.copy()
                _stdcompute(sumn, sumsq, sigma, size, nexp)
        if nexp > 1:
            avetrm = np.zeros(nexp, dtype=f32)
            for s in range(n):
                if not valid[s]:
                    continue
                _eaccum(xs[s], ys[s], self.psfx, self.psfy, temp, self.nvl, self.nfe)
                for j in range(nexp):
                    avetrm[j] = f32(avetrm[j] + f32(weights[s] * temp[j]))
            for j in range(nexp - 1, -1, -1):
                avetrm[j] = f32(avetrm[j] / avetrm[0])
            pixels = sigma.reshape(-1)
            volume = _pnorm(pconst, pixels, size)
            _ltnorm(pconst, avetrm, lut, pixels, nexp, size, volume)
        return lut

    def _fsaturated(self, oldlut, nexp, size, xs, ys, hs, valid, skys) -> int:
        """dp_fsaturated: each saturated PSF star fitted by peak with the PSF so far,
        recentred, within half the PSF radius, clipped hard; its height then scale times
        the first star's, so the next pass takes it in."""
        from types import SimpleNamespace

        from .peak import INDEFR as _IND
        from .peak import PKERR_OK, FitPars, gsubrast, pkfit

        psf = SimpleNamespace(function=self.function, pars=np.asarray(self.params, dtype=f32),
                              lut=oldlut, size=size, nvltable=self.nvl, nfextable=self.nfe,
                              height=f32(self.height))
        p = self.pars
        fp = FitPars(readnoise=p.readnoise, epadu=p.epadu, flaterr=p.flaterr,
                     proferr=p.proferr, datamin=p.datamin, datamax=p.datamax,
                     maxiter=p.maxiter, recenter=True, fitsky=False, clipexp=8,
                     cliprange=2.5)
        nfit = nsat = 0
        for s in range(len(xs)):
            if not self.stars.sat[s]:
                continue
            nsat += 1
            sub = gsubrast(self.img, xs[s], ys[s], self.psfrad)
            if sub is None:
                continue
            subim, lowx, lowy = sub
            x = f32(f32(xs[s] - f32(lowx)) + f32(1.0))
            y = f32(f32(ys[s] - f32(lowy)) + f32(1.0))
            dx = f32(f32(f32(xs[s] - f32(1.0)) / self.psfx) - f32(1.0))
            dy = f32(f32(f32(ys[s] - f32(1.0)) / self.psfy) - f32(1.0))
            ier, x, y, scale, _, errmag, chi, sharp, niter = pkfit(
                psf, fp, subim, f32(f32(0.5) * self.psfrad), x, y, dx, dy, f32(3.0), skys[s])
            if ier != PKERR_OK:
                scale = errmag = chi = sharp = _IND
                niter = 0
            else:
                nfit += 1
                xs[s] = f32(f32(x + f32(lowx)) - f32(1.0))
                ys[s] = f32(f32(y + f32(lowy)) - f32(1.0))
                hs[s] = f32(scale * hs[0])
                valid[s] = True
                errmag = f32(f32(f32(1.085736) * errmag) / scale)
                if errmag >= f32(2.0):
                    errmag = _IND
                scale = f32(np.float64(self.psfmag) - 2.5 * math.log10(np.float64(scale)))
            if nsat == 1:
                self.satmessages += ["", "Fit for saturated stars"]
            from .text import fprintf, real
            self.satmessages.append(fprintf(
                "    %6d  %7.2f  %7.2f  %8.3f  %6.3f  %3d  %7.2f  %7.2f",
                             int(self.ap.id[s]), real(xs[s]), real(ys[s]), real(scale),
                             real(errmag), niter, real(chi), real(sharp)))
        if nsat > 0:
            self.satmessages.append("")
        return nfit

    # ---------------------------------------------------------- the neighbours

    def neighbour_groups(self):
        """dp_wneistars / dp_neistars: for each PSF star, the stars near enough to
        matter to it (and theirs), moved after it in the photometry list. Returns
        [(psf star index, first neighbour, last neighbour)], 0-based, inclusive."""
        n = len(self.stars)
        top = n
        groups = []
        rsq1 = f32(f32(f32(self.psfrad + f32(f32(2.0) * self.fitrad)) + f32(1.0)) ** 2)
        rsq2 = f32(f32(f32(2.0) * self.fitrad) ** 2)
        ap = self.ap
        for p in range(n):
            nei1 = top
            for j in range(top, len(ap)):
                dx, dy = f32(ap.x[j] - ap.x[p]), f32(ap.y[j] - ap.y[p])
                if f32(f32(dx * dx) + f32(dy * dy)) > rsq1:
                    continue
                ap.swap(j, top)
                top += 1
            nei2 = top - 1
            for k in range(nei1, nei2 + 1):
                for j in range(top, len(ap)):
                    dx, dy = f32(ap.x[j] - ap.x[k]), f32(ap.y[j] - ap.y[k])
                    if f32(f32(dx * dx) + f32(dy * dy)) > rsq2:
                        continue
                    ap.swap(j, top)
                    top += 1
            groups.append((p, nei1, top - 1))
        return groups


def _g(value) -> str:
    """IRAF's %g for a message."""
    from .. import iraffmt

    return iraffmt.printf(float(value), "g", None)
