"""nstar: the stars of each group fitted together with the PSF -- nstar/dpnstar.x
(dp_nphot, dp_nxycheck, dp_nmsky, dp_nmaginit), dpnstarfit.x and dpntwrite.x.

Each group of group's file is fitted at once: every star's brightness and, with
recenter, its position, and with fitsky one sky for the group, by Stetson's damped
least squares, the pixels within fitrad of any star weighted by their expected noise
and, once the fit settles, by how far they stray. Two stars closer than the merging
radius (or too uncertain for their separation) become one; a star that fades away is
dropped and the group fitted again without it.

IRAF's bookkeeping is kept as it is, oddities included, because the numbers it writes
depend on them: dp_remove swaps the star it drops with the group's last one in the
id, position, magnitude, sky and error code arrays but not in the error, chi,
sharpness sums and pixel counts, so after a drop those belong to the place, not the
star; and the loops that drop stars run to the group's size as it was when they
started (Fortran's DO counts its trips first).

With recenter = no, dp_ntclamp's convergence test reads x[j] with j never set in that
mode: f2c keeps j from the last call that set it, so IRAF's answer depends on what the
process ran before. In a fresh process j is 0 and x[0] is the zero word before the
vector, so the test is on 0; harwood does that, and matches IRAF run so (after an
nstar with recenter = yes in the same PyRAF session, IRAF's iteration counts differ).

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..jit import jit
from .numerics import invers, mvmul
from .profile import dp_usepsf

f32 = np.float32
INDEFR = f32(1.6e38)
MAX_REAL = f32(3.402823e38)

(NSTERR_OK, NSTERR_BIGGROUP, NSTERR_INDEFSKY, NSTERR_NOPIX, NSTERR_SINGULAR,
 NSTERR_FAINT, NSTERR_MERGE, NSTERR_OFFIMAGE) = range(8)
PERROR = {0: "No_error", 1: "Big_group", 2: "Bad_sky", 3: "Npix_too_few", 4: "Singular",
          5: "Too_faint", 6: "Merged", 7: "Off_image"}


@dataclass
class NstarPars:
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


@jit
def _accumulate(sub, ixmin, iymin, ifxmin, ifxmax, ifymin, ifymax, xc, yc, mag, sky,
                gsize, xv, c, v, npix, numer, denom, sumwt, chi, rpixsq, skip, nterm,
                recenter, fitsky, groupsky, mean_sky, mingdata, maxgdata, cutoff,
                psfradsq, fitradsq, photadu, read_noise, perr, peakerr, it, clip,
                cliprange, clipexp, chigrp, function, pars, lut, npsf, nvl, nfe, height,
                psfx, psfy):
    """The pixel loop of dp_nstarfit: dp_ntomit, dp_ntskyval, dp_ntsubtract,
    dp_acsharp and dp_mataccum. Returns (sumres, grpwt)."""
    sumres = f32(0.0)
    grpwt = f32(0.0)
    p1 = pars[0]
    p2 = pars[1]
    for ypix in range(ifymin, ifymax + 1):
        ytemp = f32(ypix)
        for xpix in range(ifxmin, ifxmax + 1):
            xtemp = f32(xpix)
            datum = sub[ypix - iymin, xpix - ixmin]
            if datum < mingdata or datum > maxgdata:
                continue
            # dp_ntomit
            omit = True
            for i in range(gsize):
                skip[i] = 1
                a = f32(xtemp - xc[i])
                b = f32(ytemp - yc[i])
                rpixsq[i] = f32(f32(a * a) + f32(b * b))
                if rpixsq[i] > cutoff:
                    continue
                skip[i] = 0
                omit = False
            if omit:
                continue
            if (not fitsky) and (not groupsky):
                s = f32(0.0)
                npts = 0
                for i in range(gsize):
                    if skip[i] == 1:
                        continue
                    s = f32(s + sky[i])
                    npts += 1
                sky_value = mean_sky if npts <= 0 else f32(s / f32(npts))
            else:
                sky_value = mean_sky
            ds = f32(datum - sky_value)
            # dp_ntsubtract
            weight = f32(0.0)
            for i in range(gsize):
                if rpixsq[i] >= psfradsq:
                    continue
                dx = f32(xtemp - xc[i])
                dy = f32(ytemp - yc[i])
                deltax = f32(f32(f32(xc[i] - f32(1.0)) / psfx) - f32(1.0))
                deltay = f32(f32(f32(yc[i] - f32(1.0)) / psfy) - f32(1.0))
                val, dvdx, dvdy = dp_usepsf(function, dx, dy, height, pars, lut, npsf,
                                            nvl, nfe, deltax, deltay)
                ds = f32(ds - f32(mag[i] * val))
                if skip[i] == 1:
                    continue
                rsq = f32(rpixsq[i] / fitradsq)
                weight = max(weight, f32(f32(5.0) / f32(f32(5.0)
                                                        + f32(rsq / f32(f32(1.0) - rsq)))))
                if recenter:
                    i3 = 3 * (i + 1)
                    xv[i3 - 3] = -val
                    xv[i3 - 2] = f32(-mag[i] * dvdx)
                    xv[i3 - 1] = f32(-mag[i] * dvdy)
                else:
                    xv[i] = -val
            pred = max(f32(0.0), f32(datum - ds))
            if pred > maxgdata and it >= 4:
                continue
            t1 = f32(perr * pred)
            t2 = f32(peakerr * f32(pred - sky_value))
            sigmasq = f32(f32(f32(f32(pred / photadu) + read_noise) + f32(t1 * t1))
                          + f32(t2 * t2))
            if sigmasq <= f32(0.0):
                continue
            relerr = f32(np.float64(abs(ds)) / math.sqrt(np.float64(sigmasq)))
            sumres = f32(sumres + f32(relerr * weight))
            grpwt = f32(grpwt + weight)
            # dp_acsharp
            for i in range(gsize):
                if skip[i] == 1:
                    continue
                npix[i] += 1
                chi[i] = f32(chi[i] + f32(relerr * weight))
                sumwt[i] = f32(sumwt[i] + weight)
                a = f32(f32(xc[i] - xtemp) / p1)
                b = f32(f32(yc[i] - ytemp) / p2)
                rhosq = f32(f32(a * a) + f32(b * b))
                if rhosq > f32(36.0):
                    continue
                rhosq = f32(f32(0.6931472) * rhosq)
                dfdsig = f32(math.exp(np.float64(-rhosq)) * np.float64(f32(rhosq - f32(1.0))))
                numer[i] = f32(numer[i] + f32(f32(dfdsig * ds) / sigmasq))
                denom[i] = f32(denom[i] + f32(f32(dfdsig * dfdsig) / sigmasq))
            weight = f32(weight / sigmasq)
            if clip:
                r = np.float64(f32(relerr / f32(cliprange * chigrp)))
                p = 1.0
                e = clipexp
                b = r
                while e > 0:
                    if e & 1:
                        p *= b
                    e >>= 1
                    if e:
                        b *= b
                weight = f32(np.float64(weight) / (1.0 + p))
            dswt = f32(ds * weight)
            # dp_mataccum (1-based k, l as IRAF's, c[k-1, l-1])
            if fitsky:
                c[nterm - 1, nterm - 1] = f32(c[nterm - 1, nterm - 1] + weight)
                v[nterm - 1] = f32(v[nterm - 1] - dswt)
            for i in range(1, gsize + 1):
                if skip[i - 1] == 1:
                    continue
                if recenter:
                    i3 = i * 3
                    i3m2 = i3 - 2
                    for k in range(i3m2, i3 + 1):
                        if fitsky:
                            c[nterm - 1, k - 1] = f32(c[nterm - 1, k - 1]
                                                      - f32(xv[k - 1] * weight))
                        v[k - 1] = f32(v[k - 1] + f32(xv[k - 1] * dswt))
                    for j in range(1, i + 1):
                        if skip[j - 1] == 1:
                            continue
                        for k in range(i3m2, i3 + 1):
                            for ll in range(3 * j - 2, min(k, 3 * j) + 1):
                                c[k - 1, ll - 1] = f32(c[k - 1, ll - 1] + f32(f32(
                                    xv[k - 1] * xv[ll - 1]) * weight))
                else:
                    v[i - 1] = f32(v[i - 1] + f32(xv[i - 1] * dswt))
                    if fitsky:
                        c[nterm - 1, i - 1] = f32(c[nterm - 1, i - 1]
                                                  - f32(xv[i - 1] * weight))
                    for j in range(1, i + 1):
                        if skip[j - 1] == 1:
                            continue
                        c[i - 1, j - 1] = f32(c[i - 1, j - 1] + f32(f32(
                            xv[i - 1] * xv[j - 1]) * weight))
    return sumres, grpwt


class Group:
    """One group as dp_nphot holds it: the apsel arrays (ids, x, y, mag, sky, err,
    chi) and nstar's (nier, npix, numer, denom, sumwt), sized for the group as read."""

    def __init__(self, ngroup, ids, x, y, mag, sky):
        n = len(ids)
        self.ngroup = ngroup
        self.old_size = n
        self.size = n
        self.ids = np.array(ids, dtype=np.int64)
        self.x = np.array(x, dtype=f32)
        self.y = np.array(y, dtype=f32)
        self.mag = np.array(mag, dtype=f32)
        self.sky = np.array(sky, dtype=f32)
        self.err = np.zeros(n, dtype=f32)
        self.chi = np.zeros(n, dtype=f32)
        self.nier = np.zeros(n, dtype=np.int64)
        self.npix = np.zeros(n, dtype=np.int64)
        self.numer = np.zeros(n, dtype=f32)
        self.denom = np.zeros(n, dtype=f32)
        self.sumwt = np.zeros(n, dtype=f32)

    def remove(self, i, pier):
        """dp_remove (i 1-based)."""
        n = self.size
        self.nier[i - 1] = pier
        if i != n:
            for a in (self.ids, self.x, self.y, self.sky, self.mag, self.nier):
                a[i - 1], a[n - 1] = a[n - 1], a[i - 1]
        self.size = n - 1


class NstarFit:
    """dp_nstarfit with its static locals, for one image and PSF."""

    def __init__(self, img, psf, pars: NstarPars, fitrad, psfrad):
        self.img = img
        self.psf = psf
        self.p = pars
        self.fitrad = f32(fitrad)
        self.psfrad = f32(psfrad)
        self.say = []

    def _nterm(self, n):
        t = 3 * n if self.p.recenter else n
        return t + 1 if self.p.fitsky else t

    def _drop_sky(self, g, i):
        p = self.p
        if (not p.fitsky) and p.groupsky and g.size > 1:
            self.mean_sky = f32(f32(f32(self.mean_sky * f32(g.size)) - g.sky[i - 1])
                                / f32(g.size - 1))

    def fit(self, g: Group, cdimen, it):
        """One call of dp_nstarfit. Returns (group_size, converge, it)."""
        p, psf = self.p, self.psf
        pars = psf.pars
        if it == 1:
            self.fitradsq = f32(self.fitrad * self.fitrad)
            self.psfradsq = f32(self.psfrad * self.psfrad)
            self.cutoff = f32(f32(0.999998) * self.fitradsq)
            if p.mergerad is None:
                self.sepcrit = f32(f32(2.0) * f32(f32(pars[0] * pars[0])
                                                  + f32(pars[1] * pars[1])))
            else:
                m = f32(p.mergerad)
                self.sepcrit = f32(m * m)
            self.sepmin = min(f32(1.0), f32(f32(0.14) * self.sepcrit))
            t = f32(f32(p.readnoise) / f32(p.epadu))
            self.read_noise = f32(t * t)
            self.perr = f32(f32(0.01) * f32(p.flaterr))
            self.peakerr = f32(f32(f32(0.01) * f32(p.proferr)) / f32(pars[0] * pars[1]))
            self.mingdata = -MAX_REAL if p.datamin is None else f32(p.datamin)
            self.maxgdata = MAX_REAL if p.datamax is None else f32(p.datamax)
            self.chigrp = f32(1.0)
            self.clip = False
            self.ntmin = (3 if p.recenter else 1) + (1 if p.fitsky else 0)
            self.xold = np.zeros(cdimen, dtype=f32)
            self.clamp = np.ones(cdimen, dtype=f32)
            self.xv = np.zeros(cdimen, dtype=f32)
        nterm = self._nterm(g.size)
        while True:
            converge = False
            if g.size < 1:
                return g.size, converge, it
            if it >= 15:
                wcrit = f32(0.5)
            elif it >= 10:
                wcrit = f32(0.66667)
            elif it >= 5:
                wcrit = f32(1.0)
            else:
                wcrit = MAX_REAL
            if p.fitsky:
                self.xv[nterm - 1] = f32(-1.0)
            n = g.size
            g.chi[:n] = 0
            g.sumwt[:n] = 0
            g.numer[:n] = 0
            g.denom[:n] = 0
            g.nier[:n] = NSTERR_OK
            xmin, xmax = g.x[:n].min(), g.x[:n].max()
            ymin, ymax = g.y[:n].min(), g.y[:n].max()
            if n > 1:
                found = self._merge(g, wcrit)
                if found is not None:
                    i, j, k = found
                    # dp_nstcen
                    if g.mag[i - 1] < g.mag[j - 1]:
                        i = j
                    mi, mk = g.mag[i - 1], g.mag[k - 1]
                    g.x[i - 1] = f32(f32(g.x[i - 1] * mi) + f32(g.x[k - 1] * mk))
                    g.y[i - 1] = f32(f32(g.y[i - 1] * mi) + f32(g.y[k - 1] * mk))
                    g.mag[i - 1] = f32(mi + mk)
                    g.x[i - 1] = f32(g.x[i - 1] / g.mag[i - 1])
                    g.y[i - 1] = f32(g.y[i - 1] / g.mag[i - 1])
                    self.say.append(f"\tStar {int(g.ids[k - 1]):<5d} has merged with star "
                                    f"{int(g.ids[i - 1]):<5d}")
                    if (not p.fitsky) and p.groupsky:
                        self.mean_sky = f32(f32(f32(self.mean_sky * f32(g.size))
                                                - g.sky[k - 1]) / f32(g.size - 1))
                    g.remove(k, NSTERR_MERGE)
                    nterm = self._nterm(g.size)
                    self.clip = False
                    self.xold[:nterm] = 0
                    self.clamp[:nterm] = 1
                    it = max(1, it - 1)
                    continue
            if it == 1:
                nrows, ncols = self.img.shape
                self.ixmin = max(1, int(f32(f32(xmin - self.psfrad) - self.fitrad)) + 1)
                self.iymin = max(1, int(f32(f32(ymin - self.psfrad) - self.fitrad)) + 1)
                self.ixmax = min(ncols, int(f32(f32(xmax + self.psfrad) + self.fitrad)))
                self.iymax = min(nrows, int(f32(f32(ymax + self.psfrad) + self.fitrad)))
            ifxmin = max(self.ixmin, int(f32(xmin - self.fitrad)) + 1)
            ifymin = max(self.iymin, int(f32(ymin - self.fitrad)) + 1)
            ifxmax = min(self.ixmax, int(f32(xmax + self.fitrad)))
            ifymax = min(self.iymax, int(f32(ymax + self.fitrad)))
            v = np.zeros(cdimen, dtype=f32)
            c = np.zeros((cdimen, cdimen), dtype=f32)
            g.npix[:n] = 0
            sub = self.img[self.iymin - 1:self.iymax, self.ixmin - 1:self.ixmax]
            rpixsq = np.zeros(n, dtype=f32)
            skip = np.zeros(n, dtype=np.int64)
            sumres, grpwt = _accumulate(
                sub, self.ixmin, self.iymin, ifxmin, ifxmax, ifymin, ifymax, g.x, g.y,
                g.mag, g.sky, n, self.xv, c, v, g.npix, g.numer, g.denom, g.sumwt, g.chi,
                rpixsq, skip, nterm, p.recenter, p.fitsky, p.groupsky, self.mean_sky,
                self.mingdata, self.maxgdata, self.cutoff, self.psfradsq, self.fitradsq,
                f32(p.epadu), self.read_noise, self.perr, self.peakerr, it, self.clip,
                f32(p.cliprange), int(p.clipexp), self.chigrp, psf.function, psf.pars,
                psf.lut, psf.size, psf.nvltable, psf.nfextable, psf.height, psf.psfx,
                psf.psfy)
            # dp_ntmin: the loop runs to the size it started with.
            refit = False
            for i in range(1, n + 1):
                if g.npix[i - 1] >= 4:
                    continue
                refit = True
                self.say.append(f"\tStar {int(g.ids[i - 1]):<5d} has been deleted: too "
                                "few good pixels")
                self._drop_sky(g, i)
                g.remove(i, NSTERR_NOPIX)
                if g.size <= 0:
                    break
                nterm = self._nterm(g.size)
            if g.size < 1:
                return g.size, converge, it
            if refit:
                continue
            # dp_mreflect
            for ll in range(2, nterm + 1):
                for k in range(1, ll):
                    c[k - 1, ll - 1] = c[ll - 1, k - 1]
            nt = self.ntmin
            if grpwt > f32(nt):
                self.chigrp = f32(np.float64(f32(f32(1.2533141) * sumres)) * math.sqrt(
                    np.float64(f32(f32(1.0) / f32(grpwt * f32(grpwt - f32(nt)))))))
                self.chigrp = f32(f32(f32(f32(grpwt - f32(nt)) * self.chigrp) + f32(nt))
                                  / grpwt)
            # dp_ntchi
            for i in range(n):
                if g.sumwt[i] > f32(nt):
                    g.chi[i] = f32(np.float64(f32(f32(1.2533141) * g.chi[i])) / math.sqrt(
                        np.float64(f32(f32(g.sumwt[i] - f32(nt)) * g.sumwt[i]))))
                    g.sumwt[i] = f32(f32(f32(f32(g.sumwt[i] - f32(nt)) * g.chi[i])
                                         + f32(3.0)) / g.sumwt[i])
                else:
                    g.chi[i] = self.chigrp
                    g.sumwt[i] = grpwt
            invers(c, nterm)
            # dp_ncheckc: the loop runs to the nterm it started with.
            refit = False
            nt0 = nterm
            for j in range(1, nt0 + 1):
                if c[j - 1, j - 1] > f32(0.0):
                    continue
                refit = True
                if j == nterm and p.fitsky:
                    starno = 0
                elif p.recenter:
                    starno = (j + 2) // 3
                else:
                    starno = j
                if starno == 0:
                    for i in range(g.size):
                        self.say.append(f"\tStar {int(g.ids[i]):<5d} has been deleted: "
                                        "singular matrix")
                    g.nier[:g.size] = NSTERR_SINGULAR
                    g.size = 0
                else:
                    self.say.append(f"\tStar {int(g.ids[starno - 1]):<5d} has been "
                                    "deleted: singular matrix")
                    self._drop_sky(g, starno)
                    g.remove(starno, NSTERR_SINGULAR)
                if g.size <= 0:
                    break
                nterm = self._nterm(g.size)
            if g.size < 1:
                return g.size, converge, it
            if refit:
                continue
            mvmul(c, nterm, v, self.xv)
            refit = it <= 1
            if p.fitsky:
                noise = f32(math.sqrt(np.float64(f32(abs(f32(self.mean_sky / f32(p.epadu)))
                                                     + self.read_noise))))
                lim = f32(f32(3.0) * noise)
                xs = self.xv[nterm - 1]
                self.mean_sky = f32(self.mean_sky - max(f32(-lim), min(xs, lim)))
                if abs(xs) > f32(f32(1.0e-4) * self.mean_sky):
                    refit = True
            refit = self._clamp(g, c, refit)
            # dp_ntcentroid
            for i in range(1, n + 1):
                dx = max(f32(f32(self.ixmin) - g.x[i - 1]), f32(g.x[i - 1]
                                                                 - f32(self.ixmax)), f32(0.0))
                dy = max(f32(f32(self.iymin) - g.y[i - 1]), f32(g.y[i - 1]
                                                                 - f32(self.iymax)), f32(0.0))
                if dx <= f32(0.001) and dy <= f32(0.001):
                    continue
                a, b = f32(dx + f32(1.0)), f32(dy + f32(1.0))
                if f32(f32(a * a) + f32(b * b)) < self.fitradsq:
                    continue
                # IRAF prints the star's place in the group, not its id.
                self.say.append(f"\tStar {i:<5d} has been deleted: new center too far off "
                                "image")
                self._drop_sky(g, i)
                g.remove(i, NSTERR_OFFIMAGE)
                if g.size < 1:
                    break
                refit = True
            if g.size < 1:
                return g.size, converge, it
            nterm = self._nterm(g.size)
            n = g.size
            # dp_ntfmag
            tfaint = f32(1.0)
            tifaint = 0
            for i in range(1, n + 1):
                if g.mag[i - 1] > f32(1.0e-5):
                    continue
                if g.mag[i - 1] <= tfaint:
                    tfaint = g.mag[i - 1]
                    tifaint = i
                g.mag[i - 1] = f32(1.0e-5)
            faint = f32(0.0)
            ifaint = 0
            if tifaint <= 0:
                if refit and it < 4:
                    return g.size, converge, it
                for i in range(1, n + 1):
                    w = f32(g.err[i - 1] / g.mag[i - 1])
                    if w < faint:
                        continue
                    faint = w
                    ifaint = i
                if refit and it < p.maxiter and faint < wcrit:
                    return g.size, converge, it
            if tifaint > 0 or faint >= f32(0.5):
                m = max(tifaint, ifaint)
                self.say.append(f"\tStar {int(g.ids[m - 1]):<5d} has been deleted because "
                                "it is too faint")
                self._drop_sky(g, m)
                g.remove(m, NSTERR_FAINT)
                if g.size < 1:
                    return g.size, converge, it
                nterm = self._nterm(g.size)
                self.xold[:nterm] = 0
                self.clamp[:nterm] = 1
                self.clip = False
                it = max(1, it - 1)
                continue
            if it < p.maxiter and not self.clip:
                if p.clipexp > 0:
                    self.clip = True
                self.xold[:nterm] = 0
                self.clamp[:nterm] = np.maximum(self.clamp[:nterm], f32(0.25))
                return g.size, False, it
            return g.size, True, it

    def _merge(self, g, wcrit):
        """dp_nstmerge: (i, j, k) 1-based, or None."""
        for i in range(1, g.size + 1):
            for j in range(1, i):
                a = f32(g.x[j - 1] - g.x[i - 1])
                b = f32(g.y[j - 1] - g.y[i - 1])
                sep = f32(f32(a * a) + f32(b * b))
                if sep > self.sepcrit:
                    continue
                k = i if g.mag[i - 1] < g.mag[j - 1] else j
                if sep < self.sepmin or f32(g.err[k - 1] / g.mag[k - 1]) > wcrit:
                    return i, j, k
        return None

    def _clamp(self, g, c, redo):
        """dp_ntclamp."""
        xv, xold, clamp = self.xv, self.xold, self.clamp
        rec = self.p.recenter
        for i in range(1, g.size + 1):
            if rec:
                ll = 3 * i
                k = ll - 1
                j = ll - 2
            else:
                j = k = ll = i
            if f32(xold[j - 1] * xv[j - 1]) < f32(0.0):
                clamp[j - 1] = f32(f32(0.5) * clamp[j - 1])
            m = g.mag[i - 1]
            xj = xv[j - 1]
            d = max(f32(xj / f32(f32(0.84) * m)), f32(-xj / f32(f32(5.25) * m)))
            g.mag[i - 1] = f32(m - f32(xj / f32(f32(1.0) + f32(d / clamp[j - 1]))))
            xold[j - 1] = xj
            if rec:
                if f32(xold[k - 1] * xv[k - 1]) < f32(0.0):
                    clamp[k - 1] = f32(f32(0.5) * clamp[k - 1])
                if f32(xold[ll - 1] * xv[ll - 1]) < f32(0.0):
                    clamp[ll - 1] = f32(f32(0.5) * clamp[ll - 1])
                xk, xl = xv[k - 1], xv[ll - 1]
                g.x[i - 1] = f32(g.x[i - 1] - f32(xk / f32(f32(1.0) + f32(abs(xk) / f32(
                    clamp[k - 1] * f32(0.4))))))
                g.y[i - 1] = f32(g.y[i - 1] - f32(xl / f32(f32(1.0) + f32(abs(xl) / f32(
                    clamp[ll - 1] * f32(0.4))))))
                xold[k - 1] = xk
                xold[ll - 1] = xl
            g.err[i - 1] = f32(np.float64(g.sumwt[i - 1])
                               * math.sqrt(np.float64(c[j - 1, j - 1])))
            if redo:
                continue
            if not rec:
                # x[j] with j never set: what IRAF reads there is zero.
                xj = f32(0.0)
            if self.clip:
                if abs(xj) > max(f32(f32(0.1) * g.err[i - 1]),
                                 f32(f32(0.0005) * g.mag[i - 1])):
                    redo = True
                elif rec:
                    t = f32(f32(0.1) * g.sumwt[i - 1])
                    df = f32(t * t)
                    xk, xl = xv[k - 1], xv[ll - 1]
                    if (f32(xk * xk) > max(f32(df * c[k - 1, k - 1]), f32(4.0e-6))
                            or f32(xl * xl) > max(f32(df * c[ll - 1, ll - 1]),
                                                  f32(4.0e-6))):
                        redo = True
            else:
                if abs(xj) > max(g.err[i - 1], f32(f32(0.005) * g.mag[i - 1])):
                    redo = True
                elif rec:
                    df = f32(g.sumwt[i - 1] * g.sumwt[i - 1])
                    xk, xl = xv[k - 1], xv[ll - 1]
                    if (f32(xk * xk) > max(f32(df * c[k - 1, k - 1]), f32(4.0e-4))
                            or f32(xl * xl) > max(f32(df * c[ll - 1, ll - 1]),
                                                  f32(4.0e-4))):
                        redo = True
        return redo


@dataclass
class NstarRun:
    rows: list = field(default_factory=list)     # (group, star fields...) per star
    messages: list = field(default_factory=list)


def _fmt(v, f):
    from .text import fprintf, real

    return fprintf(f, real(v))


def nphot(img, groups, psf, pars: NstarPars, fitrad, psfrad) -> NstarRun:
    """dp_nphot on the groups [(group number, ids, x, y, mag, sky)]. fitrad, psfrad in
    pixels (psfrad the PSF's)."""
    out = NstarRun()
    say = out.messages
    fitrad = min(f32(fitrad), f32(psfrad))
    img = np.ascontiguousarray(img, dtype=f32)
    nrows, ncols = img.shape
    fitter = NstarFit(img, psf, pars, fitrad, psfrad)
    for ngroup, ids, xs, ys, mags, skys in groups:
        g = Group(ngroup, ids, xs, ys, mags, skys)
        say.append(f"Group: {ngroup:4d} contains {g.size:2d} stars")
        stat = _xycheck(g, fitrad, ncols, nrows)
        niter = 0
        if stat <= 0:
            say.append(f"\tGroup {ngroup} center is undefined: skipping" if stat < 0
                       else f"\tGroup {ngroup} is off the image: skipping")
            continue
        if g.size > pars.maxgroup:
            say.append(f"\tGroup {ngroup} larger than {pars.maxgroup} stars: skipping")
            _indef(g, NSTERR_BIGGROUP)
        else:
            s = f32(0.0)
            nsky = 0
            for v in g.sky:
                if v == INDEFR:
                    continue
                s = f32(s + v)
                nsky += 1
            if nsky <= 0:
                say.append(f"\tGroup {ngroup} sky value is undefined: skipping")
                _indef(g, NSTERR_INDEFSKY)
            else:
                fitter.mean_sky = f32(s / f32(nsky))
                for i in range(g.size):
                    if g.mag[i] == INDEFR:
                        g.mag[i] = f32(0.01)
                    else:
                        g.mag[i] = psf.relbright(g.mag[i])
                        if g.mag[i] <= f32(1.0e-4):
                            g.mag[i] = f32(0.01)
                    g.err[i] = f32(0.0)
                cdimen = 3 * g.size + 1 if pars.recenter else g.size + 1
                fitter.say = say
                niter = 1
                while niter <= pars.maxiter:
                    size, converge, niter = fitter.fit(g, cdimen, niter)
                    if size <= 0 or converge:
                        break
                    niter += 1
                niter = min(niter, pars.maxiter)
        out.rows += _write_rows(g, psf, niter, say)
    return out


def _xycheck(g, radius, ncols, nrows):
    xs = [x for x, y in zip(g.x, g.y, strict=True) if x != INDEFR and y != INDEFR]
    ys = [y for x, y in zip(g.x, g.y, strict=True) if x != INDEFR and y != INDEFR]
    if not xs:
        return -1
    if int(f32(min(xs) - radius)) + 1 > ncols or int(f32(max(xs) + radius)) < 1:
        return 0
    if int(f32(min(ys) - radius)) + 1 > nrows or int(f32(max(ys) + radius)) < 1:
        return 0
    return 1


def _indef(g, pier):
    g.mag[:] = INDEFR
    g.err[:] = INDEFR
    g.chi[:] = INDEFR
    g.nier[:] = pier
    g.numer[:] = 0
    g.denom[:] = 0


def _write_rows(g, psf, niter, say):
    """dp_xntwrite: the rows of one group, and its verbose lines."""
    rows = []
    nkeep = g.size
    if g.old_size - nkeep > 0:
        g.mag[nkeep:] = INDEFR
        g.err[nkeep:] = INDEFR
        g.chi[nkeep:] = INDEFR
    for i in range(g.old_size):
        x, y = g.x[i], g.y[i]
        if x == INDEFR or y == INDEFR:
            continue
        mag, err = g.mag[i], g.err[i]
        if mag != INDEFR:
            if err != INDEFR:
                err = f32(f32(f32(1.085736) * err) / mag)
            sharp = f32(f32(f32(f32(f32(1.4427) * psf.pars[0]) * psf.pars[1]) * g.numer[i])
                        / f32(f32(mag * psf.height) * g.denom[i]))
            if sharp < f32(-99.9) or sharp > f32(99.9):
                sharp = INDEFR
            mag = f32(np.float64(psf.psfmag) - 2.5 * math.log10(np.float64(mag)))
        else:
            sharp = INDEFR
        pier = int(g.nier[i])
        it = niter if pier == NSTERR_OK else 0
        say.append(f"\tID: {int(g.ids[i]):5d}  XCEN: {_fmt(x, '%8.2f')}  YCEN: "
                   f"{_fmt(y, '%8.2f')}  MAG: {_fmt(mag, '%8.2f')}")
        rows.append((int(g.ids[i]), g.ngroup, x, y, mag, err, g.sky[i], it, sharp,
                     g.chi[i], pier))
    return rows


NST_BANNER = ("#\n"
              "#N%4tID%10tGROUP%16tXCENTER%26tYCENTER%36tMAG%48tMERR%62tMSKY%80t\\\n"
              "#U%4t##%10t##%16tpixels%26tpixels%36tmagnitudes%48tmagnitudes%62tcounts"
              "%80t\\\n"
              "#F%4t%%-9d%10t%%-6d%16t%%-10.3f%26t%%-10.3f%36t%%-12.3f%48t%%-14.3f%62t"
              "%%-15.7g%80t \n"
              "#\n"
              "#N%12tNITER%18tSHARPNESS%30tCHI%42tPIER%48tPERROR%80t\\\n"
              "#U%12t##%18t##%30t##%42t##%48tperrors%80t\\\n"
              "#F%12t%%-17d%18t%%-12.3f%30t%%-12.3f%42t%%-6d%48t%%-13s%80t \n"
              "#\n")


def record(row) -> str:
    from .text import fprintf, real

    idn, grp, x, y, mag, err, sky, it, sharp, chi, pier = row
    return (fprintf("%-9d%10t%-6d%16t%-10.3f%26t%-10.3f%36t%-12.3f%48t%-14.3f%62t"
                    "%-15.7g%80t\\\n", idn, grp, real(x), real(y), real(mag), real(err),
                    real(sky))
            + fprintf("%12t%-6d%18t%-12.3f%30t%-12.3f%42t%-6d%48t%-13.13s%80t \n", it,
                      real(sharp), real(chi), pier, PERROR[pier]))


def header(names: dict, p: NstarPars, scale, psfmag, psfrad, fitrad, mergerad,
           observed: dict) -> str:
    """dp_xnstarpars and the banner."""
    from . import text

    rej = names.get("rejfile")
    return (text.who("nstar") + text.sparam("IMAGE", text.name(names["image"]), "imagename")
            + text.sparam("GRPFILE", text.name(names["groupfile"]), "filename")
            + text.sparam("PSFIMAGE", text.name(names["psfimage_given"]), "imagename")
            + text.sparam("NSTARFILE", text.name(names["nstarfile"]), "filename")
            + text.sparam("REJFILE", text.name(rej) if rej else '""', "filename")
            + text.rparam("SCALE", scale, "units/pix")
            + text.rparam("DATAMIN", p.datamin, "counts")
            + text.rparam("DATAMAX", p.datamax, "counts")
            + text.rparam("GAIN", p.epadu, "number")
            + text.rparam("READNOISE", p.readnoise, "electrons")
            + text.sparam("OTIME", observed.get("otime", "INDEF"), "timeunit")
            + text.rparam("XAIRMASS", observed.get("xairmass"), "number")
            + text.sparam("IFILTER", observed.get("ifilter", "INDEF"), "filter")
            + text.bparam("RECENTER", p.recenter, "switch")
            + text.bparam("FITSKY", p.fitsky, "switch")
            + text.bparam("GRPSKY", p.groupsky, "switch")
            + text.rparam("PSFMAG", psfmag, "magnitude")
            + text.rparam("PSFRAD", psfrad, "scaleunit")
            + text.rparam("FITRAD", fitrad, "scaleunit")
            + text.iparam("MAXITER", p.maxiter, "number")
            + text.iparam("MAXGROUP", p.maxgroup, "number")
            + text.rparam("FLATERROR", p.flaterr, "percentage")
            + text.rparam("PROFERROR", p.proferr, "percentage")
            + text.iparam("CLIPEXP", p.clipexp, "number")
            + text.rparam("CLIPRANGE", p.cliprange, "sigma")
            + text.rparam("MERGERAD", mergerad, "scaleunit")
            + text.banner(NST_BANNER))


def read_groups(path):
    """The groups of a group file (group's .grp, or nstar's or allstar's output with a
    GROUP column), as dp_ggroup gives them: runs of rows with the same GROUP."""
    from . import photlist
    from .select import runs

    phot, gids = photlist.read(path, groups=True)
    return [(gid, phot.id[a:b], phot.x[a:b], phot.y[a:b], phot.mag[a:b], phot.sky[a:b])
            for gid, a, b in runs(gids)]


def write(names: dict, run: NstarRun, head: str):
    from pathlib import Path

    rej = names.get("rejfile")
    good = head + "".join(record(r) for r in run.rows
                          if not (rej and r[-1] != NSTERR_OK))
    Path(names["nstarfile"]).write_text(good, encoding="utf-8")
    outs = [Path(names["nstarfile"])]
    if rej:
        Path(rej).write_text(head + "".join(record(r) for r in run.rows
                                            if r[-1] != NSTERR_OK), encoding="utf-8")
        outs.append(Path(rej))
    return outs
