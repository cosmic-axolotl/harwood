# ruff: noqa: E741
# A line-by-line port keeps IRAF's names (l).
"""allstar: every star of the frame fitted with the PSF at once, regrouped as it goes
-- allstar/dpastar.x, dpalinit.x (dp_setwt, dp_alzero, dp_strip, dp_wstinit, dp_alsky),
dpregroup.x, dprectify.x, dpalphot.x, dpalwrite.x, dpglim.x and daolib's invers2.

Stetson's ALLSTAR as IRAF has it: the stars are sorted in y and gathered, each
iteration, into groups of stars within 2 fitrad of each other; each group is fitted
(brightness, and from the second iteration on the position); a star whose fit has
settled is subtracted from a copy of the image, its noise added to the weights, and
leaves; stars that merge, fade or lose their pixels are rejected. What is left of the
copy is the subtracted image.

As in nstar, IRAF's bookkeeping is followed where it shapes the numbers: dp_alsort
and dp_regroup reorder every array but the magnitude errors, which stay with the
place; dp_alswitch moves the sum of weights, not the chi.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..jit import jit
from .numerics import mvmul, quick
from .profile import dp_usepsf, i_nint

f32 = np.float32
INDEFR = f32(1.6e38)
MAX_REAL = f32(3.402823e38)

(ALLERR_OK, ALLERR_BIGGROUP, ALLERR_INDEFSKY, ALLERR_NOPIX, ALLERR_SINGULAR,
 ALLERR_FAINT, ALLERR_MERGE, ALLERR_OFFIMAGE) = range(8)
PERROR = {0: "No_error", 1: "Big_group", 2: "Bad_sky", 3: "Npix_too_few", 4: "Singular",
          5: "Too_faint", 6: "Merged", 7: "Off_image"}


@dataclass
class AllstarPars:
    readnoise: float = 0.0
    epadu: float = 1.0
    flaterr: float = 0.75
    proferr: float = 5.0
    datamin: float | None = None
    datamax: float | None = None
    maxiter: int = 50
    recenter: bool = True
    fitsky: bool = False
    groupsky: bool = True
    clipexp: int = 6
    cliprange: float = 2.5
    mergerad: float | None = None     # pixels; None is INDEF
    maxgroup: int = 60
    annulus: float = 0.0              # pixels (sannulus / scale)
    dannulus: float = 11.0            # pixels (wsannulus / scale)


# ------------------------------------------------------------------ jit kernels

@jit
def invers2(a, n):
    """invers2: invers after zeroing the elements smaller than 1e-15."""
    tiny = f32(1.0e-15)
    for i in range(n):
        for j in range(n):
            if abs(a[i, j]) < tiny:
                a[i, j] = f32(0.0)
    for i in range(n):
        if a[i, i] == f32(0.0):
            return 1
        a[i, i] = f32(f32(1.0) / a[i, i])
        for j in range(n):
            if j == i:
                continue
            a[j, i] = f32(-a[j, i] * a[i, i])
            for k in range(n):
                if k == i:
                    continue
                a[j, k] = f32(a[j, k] + f32(a[j, i] * a[i, k]))
        for k in range(n):
            if k == i:
                continue
            a[i, k] = f32(a[i, k] * a[i, i])
    return 0


@jit
def _wstinit(data, wt, subt, xc, yc, mag, nstar, radius, x1, x2, y1, y2, psfradius,
             function, pars, lut, npsf, nvl, nfe, height, psfx, psfy):
    """dp_wstinit, the arrays cached (pixel (i, j) at [j-1, i-1])."""
    rsq = f32(radius * radius)
    psfradsq = f32(psfradius * psfradius)
    ns = 0
    nl = 0
    for j in range(y1, y2 + 1):
        for i in range(x1, x2 + 1):
            wt[j - 1, i - 1] = -abs(wt[j - 1, i - 1])
            subt[j - 1, i - 1] = f32(0.0)
        y = f32(j)
        for l in range(ns + 1, nstar + 1):
            dy = f32(y - yc[l - 1])
            if dy > radius:
                ns = l
                continue
            elif dy < -radius:
                break
            dysq = f32(dy * dy)
            lx = max(x1, min(x2, int(f32(xc[l - 1] - radius)) + 1))
            mx = max(x1, min(x2, int(f32(xc[l - 1] + radius))))
            x = f32(f32(xc[l - 1] - f32(lx)) + f32(1.0))
            # dp_wstvector on columns lx..mx.
            for q in range(1, mx - lx + 2):
                col = lx + q - 2
                dx = f32(f32(q) - x)
                if f32(f32(dx * dx) + dysq) <= rsq:
                    if wt[j - 1, col] <= -MAX_REAL:
                        continue
                    wt[j - 1, col] = abs(wt[j - 1, col])
                    subt[j - 1, col] = data[j - 1, col]
                elif dx >= f32(0.0):
                    break
        for l in range(nl + 1, nstar + 1):
            dy = f32(y - yc[l - 1])
            if dy > psfradius:
                nl = l
                continue
            elif dy < -psfradius:
                break
            dysq = f32(dy * dy)
            lx = max(x1, min(x2, int(f32(xc[l - 1] - psfradius)) + 1))
            mx = max(x1, min(x2, int(f32(xc[l - 1] + psfradius))))
            x = f32(f32(xc[l - 1] - f32(lx)) + f32(1.0))
            deltax = f32(f32(f32(xc[l - 1] - f32(1.0)) / psfx) - f32(1.0))
            deltay = f32(f32(f32(yc[l - 1] - f32(1.0)) / psfy) - f32(1.0))
            # dp_alsubstar
            for q in range(1, mx - lx + 2):
                col = lx + q - 2
                if wt[j - 1, col] < f32(0.0):
                    continue
                dx = f32(f32(q) - x)
                if f32(f32(dx * dx) + dysq) < psfradsq:
                    v, _, _ = dp_usepsf(function, dx, dy, height, pars, lut, npsf, nvl,
                                        nfe, deltax, deltay)
                    subt[j - 1, col] = f32(subt[j - 1, col] - f32(mag[l - 1] * v))
                elif dx > f32(0.0):
                    break


@jit
def _alsky(subt, wt, xc, yc, sky, nstar, x1, x2, y1, y2, rinsky, routsky, minnsky):
    """dp_alsky: each star's sky, the mean of the middle of the annulus's pixels."""
    risq = f32(rinsky * rinsky)
    rosq = f32(routsky * routsky)
    badwt = -MAX_REAL
    for s in range(nstar):
        lx = max(x1, min(x2, int(f32(xc[s] - routsky)) + 1))
        mx = max(x1, min(x2, int(f32(xc[s] + routsky))))
        ly = max(y1, min(y2, int(f32(yc[s] - routsky)) + 1))
        my = max(y1, min(y2, int(f32(yc[s] + routsky))))
        vals = np.zeros((my - ly + 1) * (mx - lx + 1), dtype=np.float32)
        nsky = 0
        for j in range(ly, my + 1):
            t = f32(f32(j) - yc[s])
            dysq = f32(t * t)
            for i in range(lx, mx + 1):
                dx = f32(f32(i) - xc[s])
                rsq = f32(f32(dx * dx) + dysq)
                if rsq > rosq:
                    if dx > f32(0.0):
                        break
                    else:
                        continue
                if rsq < risq:
                    continue
                if wt[j - 1, i - 1] <= badwt:
                    continue
                vals[nsky] = subt[j - 1, i - 1]
                nsky += 1
        if nsky > minnsky:
            index = np.zeros(nsky, dtype=np.int64)
            quick(vals, nsky, index)
            jj = i_nint(f32(f32(0.2) * f32(nsky)))
            d = f32(0.0)
            for i in range((nsky + 1) // 2 - jj, nsky // 2 + jj + 2):
                d = f32(d + vals[i - 1])
            sky[s] = f32(d / f32(nsky // 2 + 2 * jj + 2 - (nsky + 1) // 2))


@jit
def _alaccum(data, subt, wt, fixmin, fixmax, fiymin, fiymax, xc, yc, mag, sky, rpixsq,
             skip, xv, numer, denom, chi, sumwt, npix, c, v, istar, lstar, niter, clip,
             groupsky, mean_sky, fitradsq, maxgdata, photadu, pererr, peakerr, chigrp,
             cliprange, clipexp, nterm, function, pars, lut, npsf, nvl, nfe, height,
             psfx, psfy):
    """dp_alaccum with dp_alomit, dp_alsetskip, dp_alskyval, dp_alxaccum, dp_alchi and
    dp_alcaccum (star indices 1-based, arrays 0-based). Returns (sumres, grpwt)."""
    sumres = f32(0.0)
    grpwt = f32(0.0)
    nstar = lstar - istar + 1
    p1 = pars[0]
    p2 = pars[1]
    for iy in range(fiymin, fiymax + 1):
        fiy = f32(iy)
        for ix in range(fixmin, fixmax + 1):
            if wt[iy - 1, ix - 1] < f32(0.0):
                continue
            fix = f32(ix)
            omit = True
            for i in range(istar, lstar + 1):
                a = f32(fix - xc[i - 1])
                b = f32(fiy - yc[i - 1])
                rpixsq[i - 1] = f32(f32(a * a) + f32(b * b))
                if rpixsq[i - 1] < fitradsq:
                    omit = False
            if omit:
                continue
            for i in range(istar, lstar + 1):
                skip[i - 1] = 0 if rpixsq[i - 1] < fitradsq else 1
            if not groupsky:
                s = f32(0.0)
                npts = 0
                for i in range(istar, lstar + 1):
                    if skip[i - 1] == 1:
                        continue
                    s = f32(s + sky[i - 1])
                    npts += 1
                sky_value = mean_sky if npts <= 0 else f32(s / f32(npts))
            else:
                sky_value = mean_sky
            d = f32(subt[iy - 1, ix - 1] - sky_value)
            delta = max(f32(0.0), f32(data[iy - 1, ix - 1] - d))
            if delta > maxgdata and niter >= 4:
                continue
            t1 = f32(pererr * delta)
            t2 = f32(peakerr * f32(delta - sky_value))
            sigmasq = f32(f32(f32(wt[iy - 1, ix - 1] + f32(delta / photadu)) + f32(t1 * t1))
                          + f32(t2 * t2))
            if sigmasq <= f32(0.0):
                continue
            relerr = f32(np.float64(abs(d)) / math.sqrt(np.float64(sigmasq)))
            if clip and relerr > f32(100.0):
                continue
            w = f32(0.0)
            # dp_alxaccum
            for i in range(istar, lstar + 1):
                if skip[i - 1] == 1:
                    continue
                radsq = f32(rpixsq[i - 1] / fitradsq)
                if radsq >= f32(0.999999):
                    continue
                w = max(w, f32(f32(5.0) / f32(f32(5.0) + f32(radsq / f32(f32(1.0) - radsq)))))
                dx = f32(fix - xc[i - 1])
                dy = f32(fiy - yc[i - 1])
                deltax = f32(f32(f32(xc[i - 1] - f32(1.0)) / psfx) - f32(1.0))
                deltay = f32(f32(f32(yc[i - 1] - f32(1.0)) / psfy) - f32(1.0))
                value, dvdx, dvdy = dp_usepsf(function, dx, dy, height, pars, lut, npsf,
                                              nvl, nfe, deltax, deltay)
                if nterm > nstar:
                    i3 = (i - istar + 1) * 3
                    xv[i3 - 3] = -value
                    xv[i3 - 2] = f32(-mag[i - 1] * dvdx)
                    xv[i3 - 1] = f32(-mag[i - 1] * dvdy)
                else:
                    xv[i - istar] = -value
                a = f32(dx / p1)
                b = f32(dy / p2)
                rhosq = f32(f32(a * a) + f32(b * b))
                if rhosq > f32(36.0):
                    continue
                rhosq = f32(f32(0.6931472) * rhosq)
                dfdsig = f32(math.exp(np.float64(-rhosq)) * np.float64(f32(rhosq - f32(1.0))))
                numer[i - 1] = f32(numer[i - 1] + f32(f32(dfdsig * d) / sigmasq))
                denom[i - 1] = f32(denom[i - 1] + f32(f32(dfdsig * dfdsig) / sigmasq))
            dwt = f32(w * relerr)
            sumres = f32(sumres + dwt)
            grpwt = f32(grpwt + w)
            # dp_alchi
            for i in range(istar, lstar + 1):
                if skip[i - 1] == 1:
                    continue
                chi[i - 1] = f32(chi[i - 1] + dwt)
                sumwt[i - 1] = f32(sumwt[i - 1] + w)
                npix[i - 1] += 1
            w = f32(w / sigmasq)
            if clip:
                r = np.float64(f32(relerr / f32(chigrp * cliprange)))
                p = 1.0
                e = clipexp
                b2 = r
                while e > 0:
                    if e & 1:
                        p *= b2
                    e >>= 1
                    if e:
                        b2 *= b2
                w = f32(np.float64(w) / (1.0 + p))
            dwt = f32(d * w)
            # dp_alcaccum
            for i in range(istar, lstar + 1):
                if skip[i - 1] == 1:
                    continue
                if nterm > nstar:
                    i3 = (i - istar + 1) * 3
                    i3m2 = i3 - 2
                    for k in range(i3m2, i3 + 1):
                        v[k - 1] = f32(v[k - 1] + f32(xv[k - 1] * dwt))
                    for jj in range(istar, i + 1):
                        if skip[jj - 1] == 1:
                            continue
                        j3 = (jj - istar + 1) * 3
                        for k in range(i3m2, i3 + 1):
                            xkwt = f32(xv[k - 1] * w)
                            for ll in range(j3 - 2, min(k, j3) + 1):
                                c[k - 1, ll - 1] = f32(c[k - 1, ll - 1]
                                                       + f32(xv[ll - 1] * xkwt))
                else:
                    k = i - istar + 1
                    v[k - 1] = f32(v[k - 1] + f32(xv[k - 1] * dwt))
                    xkwt = f32(xv[k - 1] * w)
                    for jj in range(istar, i + 1):
                        if skip[jj - 1] == 1:
                            continue
                        ll = jj - istar + 1
                        c[k - 1, ll - 1] = f32(c[k - 1, ll - 1] + f32(xv[ll - 1] * xkwt))
    return sumres, grpwt


@jit
def _swstar(data, wt, xc, yc, mag, lx, ly, nx, ny, psfradsq, gain, pererr, peakerr,
            function, pars, lut, npsf, nvl, nfe, height, psfx, psfy):
    """dp_swstar: the star taken out of the data, its noise added to the weights."""
    deltax = f32(f32(f32(xc - f32(1.0)) / psfx) - f32(1.0))
    deltay = f32(f32(f32(yc - f32(1.0)) / psfy) - f32(1.0))
    for j in range(ly, ly + ny):
        dy = f32(f32(j) - yc)
        dysq = f32(dy * dy)
        for i in range(lx, lx + nx):
            if wt[j - 1, i - 1] <= -MAX_REAL:
                continue
            dx = f32(f32(i) - xc)
            if f32(f32(dx * dx) + dysq) >= psfradsq:
                continue
            val, _, _ = dp_usepsf(function, dx, dy, height, pars, lut, npsf, nvl, nfe,
                                  deltax, deltay)
            diff = f32(mag * val)
            data[j - 1, i - 1] = f32(data[j - 1, i - 1] - diff)
            if diff > f32(0.0):
                t = f32(peakerr * diff)
                diff = f32(f32(f32(diff / gain) + f32(f32(f32(pererr * f32(2.0))
                                                         * max(f32(0.0), data[j - 1, i - 1]))
                                                     * diff)) + f32(t * t))
                if wt[j - 1, i - 1] >= f32(0.0):
                    wt[j - 1, i - 1] = f32(wt[j - 1, i - 1] + diff)
                else:
                    wt[j - 1, i - 1] = -f32(abs(wt[j - 1, i - 1]) + diff)


# ------------------------------------------------------------------ the run

@dataclass
class AllstarRun:
    rows: list = field(default_factory=list)
    messages: list = field(default_factory=list)
    subtracted: np.ndarray | None = None


class Allstar:
    """dp_astar's arrays and loop."""

    NAMES = ("id", "x", "y", "mag", "err", "sky", "chi", "numer", "denom", "sumwt",
             "xold", "yold", "xclamp", "yclamp")

    def __init__(self, img, phot, psf, p: AllstarPars, fitrad, psfrad):
        self.psf = psf
        self.p = p
        self.fitrad = min(f32(fitrad), f32(psfrad))
        self.psfrad = f32(psfrad)
        n = len(phot)
        self.n = n
        self.nrows, self.ncols = img.shape
        self.id = np.array(phot.id, dtype=np.int64)
        self.x = np.array(phot.x, dtype=f32)
        self.y = np.array(phot.y, dtype=f32)
        self.mag = np.array(phot.mag, dtype=f32)
        self.sky = np.array(phot.sky, dtype=f32)
        self.err = np.zeros(n, dtype=f32)
        self.chi = np.zeros(n, dtype=f32)
        self.numer = np.zeros(n, dtype=f32)
        self.denom = np.zeros(n, dtype=f32)
        self.sumwt = np.zeros(n, dtype=f32)
        self.xold = np.zeros(n, dtype=f32)
        self.yold = np.zeros(n, dtype=f32)
        self.xclamp = np.zeros(n, dtype=f32)
        self.yclamp = np.zeros(n, dtype=f32)
        self.skip = np.zeros(n, dtype=np.int64)
        self.aier = np.zeros(n, dtype=np.int64)
        self.last = np.zeros(n, dtype=np.int64)
        self.npix = np.zeros(n, dtype=np.int64)
        self.rpixsq = np.zeros(n, dtype=f32)
        self.data = np.array(img, dtype=f32)
        lo = -MAX_REAL if p.datamin is None else f32(p.datamin)
        hi = MAX_REAL if p.datamax is None else f32(p.datamax)
        t = f32(f32(p.readnoise) / f32(p.epadu))
        rdn = f32(t * t)
        self.wt = np.where((self.data < lo) | (self.data > hi), -MAX_REAL, rdn).astype(f32)
        self.subt = np.zeros_like(self.data)
        self.cdimen = 3 * p.maxgroup + 1 if p.recenter else p.maxgroup + 1
        self.xv = np.zeros(self.cdimen, dtype=f32)
        self.say = []
        self.rows = []
        if psf.size == 0:
            self.psfradius = self.psfrad
        else:
            self.psfradius = f32(f32(f32(f32(psf.size - 1) / f32(2.0)) - f32(1.0))
                                 / f32(2.0))

    # -------------------------------------------------- array helpers

    def _rectify(self, names, index, n):
        order = index[:n] - 1
        for name in names:
            a = getattr(self, name)
            a[:n] = a[:n][order].copy()

    def _psfargs(self):
        psf = self.psf
        return (psf.function, psf.pars, psf.lut, psf.size, psf.nvltable, psf.nfextable,
                psf.height, psf.psfx, psf.psfy)

    # -------------------------------------------------- dp_strip

    def strip(self, nstar, sepradsq):
        if nstar <= 1:
            return nstar
        index = np.zeros(nstar, dtype=np.int64)
        quick(self.y, nstar, index)
        self._rectify(("id", "x", "mag", "sky"), index, nstar)
        seprad = f32(math.sqrt(np.float64(sepradsq)))
        x, y, mag, skip, aier, ids = self.x, self.y, self.mag, self.skip, self.aier, self.id
        fr = self.fitrad

        def check(i):
            if x[i] == INDEFR or y[i] == INDEFR:
                why = f"REJECTING: Star {int(ids[i])} has an undefined x or y value"
            elif (int(f32(x[i] - fr)) + 1 > self.ncols or int(f32(x[i] + fr)) < 1
                  or int(f32(y[i] - fr)) + 1 > self.nrows or int(f32(y[i] + fr)) < 1):
                why = f"REJECTING: Star {int(ids[i])} is outside the image"
            else:
                return
            mag[i] = INDEFR
            skip[i] = 1
            aier[i] = ALLERR_OFFIMAGE
            self.say.append(why)

        for i in range(nstar - 1):
            if skip[i]:
                continue
            check(i)
            if skip[i]:
                continue
            for j in range(i + 1, nstar):
                if skip[j]:
                    continue
                check(j)
                if skip[j]:
                    continue
                dy = f32(y[j] - y[i])
                if dy > seprad:
                    break
                dx = f32(x[j] - x[i])
                if abs(dx) > seprad:
                    continue
                if f32(f32(dx * dx) + f32(dy * dy)) > sepradsq:
                    continue
                if mag[j] <= mag[i]:
                    mag[j] = INDEFR
                    skip[j] = 1
                    aier[j] = ALLERR_MERGE
                    self.say.append(f"REJECTING: Star {int(ids[j])} has merged with star "
                                    f"{int(ids[i])}")
                else:
                    mag[i] = INDEFR
                    skip[i] = 1
                    aier[i] = ALLERR_MERGE
                    self.say.append(f"REJECTING: Star {int(ids[i])} has merged with star "
                                    f"{int(ids[j])}")
                    break
        i = 1
        while i <= nstar:
            while nstar >= 1 and skip[nstar - 1]:
                nstar -= 1
            if i > nstar:
                break
            if not skip[i - 1]:
                i += 1
                continue
            a, b = i - 1, nstar - 1
            for arr in (ids, x, y, mag, self.sky, aier):
                arr[a], arr[b] = arr[b], arr[a]
            skip[a] = 0
            skip[b] = 1
            nstar -= 1
            i += 1
        return nstar

    # -------------------------------------------------- dp_regroup

    def regroup(self, istar, nstar, radius):
        """dp_regroup on the stars istar..istar+nstar-1 (istar 1-based)."""
        o = istar - 1
        last = self.last
        if nstar <= 1:
            last[o] = 1
            return
        critrad = f32(f32(2.0) * radius)
        critradsq = f32(critrad * critrad)
        y = self.y[o:o + nstar]
        x = self.x[o:o + nstar]
        index = np.zeros(nstar, dtype=np.int64)
        yy = y.copy()
        quick(yy, nstar, index)
        y[:] = yy
        x[:] = x[index - 1].copy()
        itop = 2
        for itest in range(1, nstar + 1):
            last[o + itest - 1] = 0
            if itest == itop:
                j = itest - 1
                if j > 0:
                    last[o + j - 1] = 1
                itop += 1
                if itop > nstar:
                    last[o + itest - 1] = 1
                    break
            xtest = x[itest - 1]
            ytest = y[itest - 1]
            done = False
            for i in range(itop, nstar + 1):
                dy = f32(y[i - 1] - ytest)
                if dy > critrad:
                    break
                dx = f32(x[i - 1] - xtest)
                if abs(dx) > critrad:
                    continue
                if f32(f32(dx * dx) + f32(dy * dy)) > critradsq:
                    continue
                # dp_rgswap (itop, i)
                xh, yh, ih = x[i - 1], y[i - 1], index[i - 1]
                for k in range(i, itop, -1):
                    x[k - 1] = x[k - 2]
                    y[k - 1] = y[k - 2]
                    index[k - 1] = index[k - 2]
                x[itop - 1], y[itop - 1], index[itop - 1] = xh, yh, ih
                itop += 1
                if itop > nstar:
                    for k in range(itest, nstar):
                        last[o + k - 1] = 0
                    last[o + nstar - 1] = 1
                    done = True
                    break
            if done or itop > nstar:
                break
        order = index - 1
        for name in ("id", "mag", "sky", "sumwt", "xold", "yold", "xclamp", "yclamp"):
            a = getattr(self, name)
            a[o:o + nstar] = a[o:o + nstar][order].copy()

    # -------------------------------------------------- writing

    def write_rows(self, istar, lstar, niter, csharp):
        """dp_xalwrite for the stars istar..lstar (1-based)."""
        from .text import fprintf, real  # noqa: F401  (kept for symmetry with record)

        psfmag = self.psf.psfmag
        for i in range(istar - 1, lstar):
            if not self.skip[i]:
                continue
            if self.x[i] == INDEFR or self.y[i] == INDEFR:
                continue
            m = self.mag[i]
            if m == INDEFR or m <= f32(0.0) or self.denom[i] == f32(0.0):
                self.mag[i] = INDEFR
                it = 0
                err = INDEFR
                sharp = INDEFR
                self.chi[i] = INDEFR
            else:
                if self.err[i] <= f32(0.0):
                    err = f32(0.0)
                else:
                    err = f32(f32(f32(1.085736) * self.err[i]) / m)
                sharp = f32(f32(csharp * self.numer[i]) / f32(m * self.denom[i]))
                sharp = max(f32(-99.99), min(sharp, f32(99.99)))
                self.mag[i] = f32(np.float64(psfmag) - 2.5 * math.log10(np.float64(m)))
                it = niter
            self.rows.append((int(self.id[i]), self.x[i], self.y[i], self.mag[i], err,
                              self.sky[i], it, sharp, self.chi[i], int(self.aier[i])))

    # -------------------------------------------------- dp_astar

    def run(self) -> AllstarRun:
        p, psf = self.p, self.psf
        pars = psf.pars
        nstar = self.n
        v0, _, _ = dp_usepsf(psf.function, f32(0.0), f32(0.0), psf.height, pars, psf.lut,
                             psf.size, psf.nvltable, psf.nfextable, f32(0.0), f32(0.0))
        csharp = f32(f32(f32(f32(1.4427) * pars[0]) * pars[1]) / v0)
        if p.mergerad is None:
            sepcrt = f32(f32(2.0) * f32(f32(pars[0] * pars[0]) + f32(pars[1] * pars[1])))
        else:
            m = f32(p.mergerad)
            sepcrt = f32(m * m)
        sepmin = min(f32(1.0), f32(f32(0.14) * sepcrt))
        # dp_alzero
        faint = f32(psf.psfmag + f32(12.5))
        for i in range(nstar):
            if self.mag[i] == INDEFR or self.mag[i] >= faint:
                self.mag[i] = f32(0.003)
            else:
                self.mag[i] = psf.relbright(self.mag[i])
        self.skip[:] = 0
        self.aier[:] = ALLERR_OK
        nstar = self.strip(nstar, sepmin)
        self.write_rows(nstar + 1, self.n, 0, csharp)
        clmpmx = f32(f32(0.25) * self.fitrad)
        self.xold[:nstar] = 0
        self.yold[:nstar] = 0
        self.xclamp[:nstar] = clmpmx
        self.yclamp[:nstar] = clmpmx
        self.sumwt[:nstar] = 1
        niter = 1
        while nstar > 0 and niter <= p.maxiter:
            self.say.append(f"NITER = {niter}")
            clip = p.clipexp != 0 and niter >= 4
            if niter >= 15:
                wcrit = f32(2.0)
            elif niter >= 10:
                wcrit = f32(1.5)
            elif niter >= 5:
                wcrit = f32(1.0)
            else:
                wcrit = f32(0.0)
            index = np.zeros(nstar, dtype=np.int64)
            quick(self.y, nstar, index)
            self._rectify(("id", "x", "mag", "sky", "sumwt", "xold", "yold", "xclamp",
                           "yclamp"), index, nstar)
            ann = f32(p.annulus)
            outer = f32(ann + f32(p.dannulus))
            if p.fitsky and niter % 3 == 0:
                newsky = True
                radius = outer if outer > self.fitrad else self.fitrad
            else:
                newsky = False
                radius = self.fitrad
            xmin, xmax = self.x[:nstar].min(), self.x[:nstar].max()
            ymin, ymax = self.y[:nstar].min(), self.y[:nstar].max()
            x1 = max(1, min(self.ncols, int(f32(xmin - radius)) + 1))
            x2 = max(1, min(self.ncols, int(f32(xmax + radius))))
            y1 = max(1, min(self.nrows, int(f32(ymin - radius)) + 1))
            y2 = max(1, min(self.nrows, int(f32(ymax + radius))))
            _wstinit(self.data, self.wt, self.subt, self.x, self.y, self.mag, nstar, radius,
                     x1, x2, y1, y2, self.psfradius, *self._psfargs())
            if newsky:
                _alsky(self.subt, self.wt, self.x, self.y, self.sky, nstar, x1, x2, y1, y2,
                       ann, outer, 100)
            self.regroup(1, nstar, self.fitrad)
            self.aier[:nstar] = ALLERR_OK
            istar = 1
            while istar <= nstar:
                lstar = self.alphot(nstar, istar, niter, sepcrt, sepmin, wcrit, clip, clmpmx)
                self.write_rows(istar, lstar, niter, csharp)
                istar = lstar + 1
            nstar = self._alnstar(nstar)
            istar = 1
            while istar < nstar and nstar > 0:
                nstar = self._alswitch(istar, nstar)
                istar += 1
            niter += 1
        return AllstarRun(self.rows, self.say, self.data)

    def _alnstar(self, nstar):
        while nstar > 0 and self.skip[nstar - 1]:
            nstar -= 1
        return nstar

    def _alswitch(self, istar, nstar):
        a, b = istar - 1, nstar - 1
        if self.skip[a]:
            for name in ("id", "x", "y", "mag", "err", "sky", "sumwt", "xold", "yold",
                         "xclamp", "yclamp"):
                arr = getattr(self, name)
                arr[a] = arr[b]
            self.skip[a] = 0
            nstar = self._alnstar(nstar - 1)
        return nstar

    # -------------------------------------------------- dp_alphot

    def _reject(self, i, code):
        self.mag[i - 1] = INDEFR
        self.skip[i - 1] = 1
        self.aier[i - 1] = code

    def _reset_clamps(self, istar, nstar, clampmax):
        o = istar - 1
        self.xold[o:o + nstar] = 0
        self.yold[o:o + nstar] = 0
        half = f32(f32(0.5) * clampmax)
        self.xclamp[o:o + nstar] = np.maximum(self.xclamp[o:o + nstar], half)
        self.yclamp[o:o + nstar] = np.maximum(self.yclamp[o:o + nstar], half)

    def alphot(self, ntot, istar, niter, sepcrit, sepmin, wcrit, clip, clampmax):
        p, psf = self.p, self.psf
        pars = psf.pars
        radius = self.fitrad
        totradius = f32(f32(self.fitrad + self.psfrad) + f32(1.0))
        cdimen = self.cdimen
        pererr = f32(f32(0.01) * f32(p.flaterr))
        peakerr = f32(f32(f32(0.01) * f32(p.proferr)) / f32(pars[0] * pars[1]))
        regroup = False
        xmin = xmax = ymin = ymax = f32(0.0)
        while True:
            lstar = istar
            while lstar <= ntot:
                if self.last[lstar - 1]:
                    break
                lstar += 1
            if lstar > ntot:
                lstar = ntot
            nstar = lstar - istar + 1
            o = istar - 1
            if not regroup:
                xmin, xmax = self.x[o:lstar].min(), self.x[o:lstar].max()
                ymin, ymax = self.y[o:lstar].min(), self.y[o:lstar].max()
            if nstar > p.maxgroup:
                self.say.append(f"Group too large: {nstar:5d}  Fitting Radius: "
                                f"{_fmt(radius, '%5.2f')}  Regrouping")
                radius = f32(f32(0.95) * radius)
                limit = f32(1.2) if (p.recenter and niter >= 2) else f32(0.8)
                if radius < limit:
                    fstar = 0
                    fnt = MAX_REAL
                    for i in range(istar, lstar + 1):
                        if self.mag[i - 1] >= fnt:
                            continue
                        fnt = self.mag[i - 1]
                        fstar = i
                    self._reject(fstar, ALLERR_BIGGROUP)
                    self.say.append(f"REJECTING: Star ID: {int(self.id[fstar - 1])} Group "
                                    "too dense to reduce")
                    return lstar
                self.regroup(istar, nstar, radius)
                regroup = True
                continue
            s = f32(0.0)
            nsky = 0
            for i in range(o, lstar):
                if self.sky[i] == INDEFR:
                    continue
                s = f32(s + self.sky[i])
                nsky += 1
            if nsky <= 0:
                for i in range(istar, lstar + 1):
                    self._reject(i, ALLERR_INDEFSKY)
                for i in range(istar, lstar + 1):
                    self.say.append(f"REJECTING: Star ID: {int(self.id[i - 1])} Group sky "
                                    "value is undefined")
                return lstar
            mean_sky = f32(s / f32(nsky))
            nterm = 3 * nstar if (p.recenter and niter >= 2) else nstar
            t = f32(0.0)
            for i in range(o, lstar):
                t = f32(t + self.sumwt[i])
            chigrp = f32(t / f32(nstar))
            for a in (self.chi, self.sumwt, self.numer, self.denom):
                a[o:lstar] = 0
            self.npix[o:lstar] = 0
            v = np.zeros(cdimen, dtype=f32)
            c = np.zeros((cdimen, cdimen), dtype=f32)
            ixmin = min(self.ncols, max(1, int(f32(xmin - totradius)) + 1))
            ixmax = min(self.ncols, max(1, int(f32(xmax + totradius))))
            iymin = min(self.nrows, max(1, int(f32(ymin - totradius)) + 1))
            iymax = min(self.nrows, max(1, int(f32(ymax + totradius))))
            fixmin = min(ixmax, max(ixmin, int(f32(xmin - self.fitrad)) + 1))
            fixmax = min(ixmax, max(ixmin, int(f32(xmax + self.fitrad))))
            fiymin = min(iymax, max(iymin, int(f32(ymin - self.fitrad)) + 1))
            fiymax = min(iymax, max(iymin, int(f32(ymax + self.fitrad))))
            fitradsq = f32(self.fitrad * self.fitrad)
            maxgdata = MAX_REAL if p.datamax is None else f32(p.datamax)
            sumres, grpwt = _alaccum(
                self.data, self.subt, self.wt, fixmin, fixmax, fiymin, fiymax, self.x,
                self.y, self.mag, self.sky, self.rpixsq, self.skip, self.xv, self.numer,
                self.denom, self.chi, self.sumwt, self.npix, c, v, istar, lstar, niter, clip,
                p.groupsky, mean_sky, fitradsq, maxgdata, f32(p.epadu), pererr, peakerr,
                chigrp, f32(p.cliprange), int(p.clipexp), nterm, *self._psfargs())
            for ll in range(2, nterm + 1):
                for k in range(1, ll):
                    c[k - 1, ll - 1] = c[ll - 1, k - 1]
            if grpwt > f32(nterm):
                chigrp = f32(np.float64(f32(f32(1.2533141) * sumres)) / math.sqrt(
                    np.float64(f32(grpwt * f32(grpwt - f32(nterm))))))
                chigrp = f32(f32(f32(f32(grpwt - f32(3.0)) * chigrp) + f32(3.0)) / grpwt)
            else:
                chigrp = f32(1.0)
            if self._alredo(istar, lstar, niter, chigrp):
                return lstar
            invers2(c, nterm)
            # dp_checkc
            for j in range(1, nterm + 1):
                if c[j - 1, j - 1] > f32(0.0):
                    continue
                starno = (j + 2) // 3 if (p.recenter and niter >= 2) else j
                starno = starno + istar - 1
                self.skip[starno - 1] = 1
                self.say.append(f"REJECTING: Star ID: {int(self.id[starno - 1])} generated "
                                "a fitting error")
                self.aier[starno - 1] = ALLERR_SINGULAR
                self.mag[starno - 1] = INDEFR
                return lstar
            mvmul(c, nterm, v, self.xv)
            self._alclamp(istar, lstar, c, niter, clampmax, pererr, peakerr)
            if nstar > 1:
                found = self._almerge(istar, lstar, sepcrit, sepmin, wcrit)
                if found is not None:
                    k, ll = found
                    x, y, mag = self.x, self.y, self.mag
                    x[ll - 1] = f32(f32(x[ll - 1] * mag[ll - 1]) + f32(x[k - 1] * mag[k - 1]))
                    y[ll - 1] = f32(f32(y[ll - 1] * mag[ll - 1]) + f32(y[k - 1] * mag[k - 1]))
                    mag[ll - 1] = f32(mag[ll - 1] + mag[k - 1])
                    x[ll - 1] = f32(x[ll - 1] / mag[ll - 1])
                    y[ll - 1] = f32(y[ll - 1] / mag[ll - 1])
                    self.say.append(f"REJECTING: Star ID: {int(self.id[k - 1])} has merged "
                                    f"with star ID: {int(self.id[ll - 1])}")
                    self._reject(k, ALLERR_MERGE)
                    self._reset_clamps(istar, nstar, clampmax)
            if niter <= 3:
                return lstar
            # dp_alfaint
            fnt = f32(1.0e-5)
            ifaint = 0
            for i in range(istar, lstar + 1):
                if self.skip[i - 1]:
                    return lstar
                if self.mag[i - 1] < fnt:
                    fnt = self.mag[i - 1]
                    ifaint = i
                if self.mag[i - 1] < f32(1.0e-5):
                    self.mag[i - 1] = f32(1.0e-5)
            if ifaint > 0:
                self.say.append(f"REJECTING: Star ID: {int(self.id[ifaint - 1])} is too faint")
                self._reject(ifaint, ALLERR_FAINT)
                self._reset_clamps(istar, nstar, clampmax)
            elif niter >= 5:
                fnt = MAX_REAL
                ifaint = 0
                with np.errstate(divide="ignore", invalid="ignore"):
                    for i in range(istar, lstar + 1):
                        w = f32(self.mag[i - 1] / self.err[i - 1])
                        if w < fnt:
                            fnt = w
                            ifaint = i
                if fnt < wcrit:
                    self.say.append(f"REJECTING: Star ID: {int(self.id[ifaint - 1])} is too "
                                    "faint")
                    self._reject(ifaint, ALLERR_FAINT)
                    self._reset_clamps(istar, nstar, clampmax)
            return lstar

    def _alredo(self, istar, lstar, niter, chigrp):
        redo = False
        center = self.p.recenter and niter >= 2
        lim = f32(3.0) if center else f32(1.0)
        for i in range(istar - 1, lstar):
            if self.npix[i] < 4:
                redo = True
                self.skip[i] = 1
                self.say.append(f"REJECTING: Star ID: {int(self.id[i])} has too few good "
                                "pixels")
                self.aier[i] = ALLERR_NOPIX
                self.mag[i] = INDEFR
            else:
                self.skip[i] = 0
                sw = self.sumwt[i]
                if sw > lim:
                    self.chi[i] = f32(np.float64(f32(f32(1.2533141) * self.chi[i]))
                                      / math.sqrt(np.float64(f32(sw * f32(sw - lim)))))
                    self.sumwt[i] = f32(f32(f32(f32(sw - f32(3.0)) * self.chi[i])
                                            + f32(3.0)) / sw)
                else:
                    self.chi[i] = chigrp
        return redo

    def _almerge(self, istar, lstar, sepcrit, sepmin, wcrit):
        rsq = sepcrit
        merge = False
        k = ll = 0
        x, y, mag, skip = self.x, self.y, self.mag, self.skip
        for i in range(istar + 1, lstar + 1):
            if skip[i - 1]:
                continue
            for j in range(istar, i):
                if skip[j - 1]:
                    continue
                a = f32(x[i - 1] - x[j - 1])
                b = f32(y[i - 1] - y[j - 1])
                sep = f32(f32(a * a) + f32(b * b))
                if sep >= rsq:
                    continue
                rsq = sep
                if mag[i - 1] < mag[j - 1]:
                    k, ll = i, j
                else:
                    k, ll = j, i
                merge = True
        if not merge:
            return None
        if rsq > sepmin and mag[k - 1] > f32(wcrit * self.err[k - 1]):
            return None
        return k, ll

    def _alclamp(self, istar, lstar, c, niter, clampmax, pererr, peakerr):
        p = self.p
        xv = self.xv
        psfradsq = f32(self.psfradius * self.psfradius)
        x, y, mag, err, sumwt = self.x, self.y, self.mag, self.err, self.sumwt
        for i in range(istar, lstar + 1):
            q = i - 1
            if p.recenter and niter >= 2:
                ll = 3 * (i - istar + 1)
                k = ll - 1
                j = ll - 2
                xk, xl, xj = xv[k - 1], xv[ll - 1], xv[j - 1]
                if f32(self.xold[q] * xk) < f32(0.0):
                    self.xclamp[q] = max(f32(0.001), f32(f32(0.5) * self.xclamp[q]))
                else:
                    self.xclamp[q] = min(clampmax, f32(f32(1.2) * self.xclamp[q]))
                x[q] = f32(x[q] - f32(xk / f32(f32(1.0) + abs(f32(xk / self.xclamp[q])))))
                self.xold[q] = xk
                if f32(self.yold[q] * xl) < f32(0.0):
                    self.yclamp[q] = max(f32(0.001), f32(f32(0.5) * self.yclamp[q]))
                else:
                    self.yclamp[q] = min(clampmax, f32(f32(1.2) * self.yclamp[q]))
                y[q] = f32(y[q] - f32(xl / f32(f32(1.0) + abs(f32(xl / self.yclamp[q])))))
                self.yold[q] = xl
                m = mag[q]
                d = max(f32(xj / f32(f32(0.84) * m)), f32(-xj / f32(f32(5.25) * m)))
                mag[q] = f32(m - f32(xj / f32(f32(1.0) + d)))
                err[q] = f32(np.float64(sumwt[q]) * math.sqrt(np.float64(c[j - 1, j - 1])))
                if niter >= 4:
                    redo = False
                    if abs(xj) > max(f32(f32(0.1) * err[q]), f32(f32(0.0005) * mag[q])):
                        redo = True
                    else:
                        t = f32(f32(0.1) * sumwt[q])
                        df = f32(t * t)
                        if (f32(xk * xk) > max(f32(df * c[k - 1, k - 1]), f32(4.0e-6))
                                or f32(xl * xl) > max(f32(df * c[ll - 1, ll - 1]),
                                                      f32(4.0e-6))):
                            redo = True
                else:
                    redo = True
            else:
                j = i - istar + 1
                xj = xv[j - 1]
                m = mag[q]
                mag[q] = f32(m - f32(xj / f32(f32(1.0) + f32(f32(1.2) * abs(f32(xj / m))))))
                err[q] = f32(np.float64(sumwt[q]) * math.sqrt(np.float64(c[j - 1, j - 1])))
                if niter >= 2:
                    redo = abs(xj) > max(f32(f32(0.1) * err[q]), f32(f32(0.0005) * mag[q]))
                else:
                    redo = True
            if mag[q] < f32(f32(2.0) * err[q]):
                redo = True
            if niter >= p.maxiter:
                redo = False
            if redo and niter < p.maxiter:
                continue
            # dp_glim on the whole image (the data are cached).
            lx = max(0, min(self.ncols, int(f32(x[q] - self.psfradius)))) + 1
            mx = max(1, min(self.ncols, int(f32(x[q] + self.psfradius))))
            ly = max(0, min(self.nrows, int(f32(y[q] - self.psfradius)))) + 1
            my = max(1, min(self.nrows, int(f32(y[q] + self.psfradius))))
            _swstar(self.data, self.wt, x[q], y[q], mag[q], lx, ly, mx - lx + 1,
                    my - ly + 1, psfradsq, f32(p.epadu), pererr, peakerr, *self._psfargs())
            self.skip[q] = 1
            shown = INDEFR if mag[q] <= f32(0.0) else f32(
                np.float64(self.psf.psfmag) - 2.5 * math.log10(np.float64(mag[q])))
            self.say.append(f"FITTING:   ID: {int(self.id[q]):5d}  XCEN: {_fmt(x[q], '%8.2f')}"
                            f"  YCEN: {_fmt(y[q], '%8.2f')}  MAG: {_fmt(shown, '%8.2f')}")


def _fmt(v, f):
    from .text import fprintf, real

    return fprintf(f, real(v))


def allstar(img, phot, psf, p: AllstarPars, fitrad, psfrad) -> AllstarRun:
    """dp_astar. fitrad and psfrad in pixels (psfrad the PSF's)."""
    return Allstar(img, phot, psf, p, fitrad, psfrad).run()


AL_BANNER = ("#\n"
             "#N%4tID%10tXCENTER%20tYCENTER%30tMAG%42tMERR%56tMSKY%71tNITER%80t\\\n"
             "#U%4t##%10tpixels%20tpixels%30tmagnitudes%42tmagnitudes%56tcounts%71t##%80t\\\n"
             "#F%4t%%-9d%10t%%-10.3f%20t%%-10.3f%30t%%-12.3f%42t%%-14.3f%56t%%-15.7g%71t"
             "%%-6d%80t \n"
             "#\n"
             "#N%12tSHARPNESS%24tCHI%36tPIER%42tPERROR%80t\\\n"
             "#U%12t##%24t##%36t##%42tperrors%80t\\\n"
             "#F%12t%%-23.3f%24t%%-12.3f%36t%%-6d%42t%%-13s%80t \n"
             "#\n")


def record(row) -> str:
    from .text import fprintf, real

    idn, x, y, mag, err, sky, it, sharp, chi, pier = row
    return (fprintf("%-9d%10t%-10.3f%20t%-10.3f%30t%-12.3f%42t%-14.3f%56t%-15.7g%71t"
                    "%-6d%80t\\\n", idn, real(x), real(y), real(mag), real(err), real(sky),
                    it)
            + fprintf("%12t%-12.3f%24t%-12.3f%36t%-6d%42t%-13.13s%80t \n", real(sharp),
                      real(chi), pier, PERROR[pier]))


def header(names: dict, p: AllstarPars, scale, psfmag, psfrad, fitrad, sannulus,
           sdannulus, mergerad, observed: dict) -> str:
    """dp_xalpars and the banner."""
    from . import text

    rej = names.get("rejfile")
    return (text.who("allstar") + text.sparam("IMAGE", text.name(names["image"]), "imagename")
            + text.sparam("PHOTFILE", text.name(names["photfile"]), "filename")
            + text.sparam("PSFIMAGE", text.name(names["psfimage_given"]), "imagename")
            + text.sparam("ALLSTARFILE", text.name(names["allstarfile"]), "filename")
            + text.sparam("REJFILE", text.name(rej) if rej else '""', "filename")
            + text.sparam("SUBIMAGE", text.name(names["subimage_given"]), "imagename")
            + text.rparam("SCALE", scale, "units/pix")
            + text.rparam("DATAMIN", p.datamin, "counts")
            + text.rparam("DATAMAX", p.datamax, "counts")
            + text.rparam("GAIN", p.epadu, "e-/adu")
            + text.rparam("READNOISE", p.readnoise, "electrons")
            + text.sparam("OTIME", observed.get("otime", "INDEF"), "timeunit")
            + text.rparam("XAIRMASS", observed.get("xairmass"), "number")
            + text.sparam("IFILTER", observed.get("ifilter", "INDEF"), "filter")
            + text.bparam("RECENTER", p.recenter, "switch")
            + text.bparam("GRPSKY", p.groupsky, "switch")
            + text.bparam("FITSKY", p.fitsky, "switch")
            + text.rparam("PSFMAG", psfmag, "magnitude")
            + text.rparam("PSFRAD", psfrad, "scaleunit")
            + text.rparam("FITRAD", fitrad, "scaleunit")
            + text.rparam("ANNULUS", sannulus, "scaleunit")
            + text.rparam("DANNULUS", sdannulus, "scaleunit")
            + text.iparam("MAXITER", p.maxiter, "number")
            + text.iparam("MAXGROUP", p.maxgroup, "number")
            + text.rparam("FLATERROR", p.flaterr, "percentage")
            + text.rparam("PROFERROR", p.proferr, "percentage")
            + text.iparam("CLIPEXP", p.clipexp, "number")
            + text.rparam("CLIPRANGE", p.cliprange, "sigma")
            + text.rparam("MERGERAD", mergerad, "scaleunit")
            + text.banner(AL_BANNER))


def write(names: dict, run: AllstarRun, head: str):
    from pathlib import Path

    rej = names.get("rejfile")
    good = head + "".join(record(r) for r in run.rows if not (rej and r[-1] != ALLERR_OK))
    Path(names["allstarfile"]).write_text(good, encoding="utf-8")
    outs = [Path(names["allstarfile"])]
    if rej:
        Path(rej).write_text(head + "".join(record(r) for r in run.rows
                                            if r[-1] != ALLERR_OK), encoding="utf-8")
        outs.append(Path(rej))
    return outs
