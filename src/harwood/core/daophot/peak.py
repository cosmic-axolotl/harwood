"""peak: one star at a time fitted with the PSF -- peak/dppkfit.x (dp_pkfit,
dp_fitbuild), dppeakphot.x and dppkwrite.x.

Each star's brightness relative to the PSF star, and with recenter its position, and
with fitsky its sky, by Stetson's damped least squares: pixels within fitrad weighted
by their distance and their expected noise (photons, read noise, the flat-field and
profile errors), and after the first convergence by how far they stray (clipexp,
cliprange), until the changes settle; then the sharpness and chi.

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

PKERR_OK, PKERR_INDEFSKY, PKERR_NOPIX, PKERR_SINGULAR, PKERR_FAINT = 0, 1, 2, 3, 4
PERROR = {0: "No_error", 1: "Bad_sky", 2: "Npix_too_few", 3: "Singular", 4: "Too_faint"}
DELTA_MAG = f32(5.0)


@dataclass
class FitPars:
    """What dp_pkfit reads from the daophot structure."""

    readnoise: float = 0.0
    epadu: float = 1.0
    flaterr: float = 0.75
    proferr: float = 5.0
    datamin: float | None = None
    datamax: float | None = None
    maxiter: int = 50
    recenter: bool = True
    fitsky: bool = False
    clipexp: int = 6
    cliprange: float = 2.5


@jit
def _fitbuild(subim, nx, ny, radius, x, y, xfrom, yfrom, rel_bright, sky, chiold, clip,
              it, normal, resid, deriv, nterm, recenter, fitsky, photadu, read_noise,
              pererr, peakerr, datamin, datamax, cliprange, clipexp, function, pars, lut,
              npsf, nvl, nfe, height):
    """dp_fitbuild: the normal equations from the pixels within radius. Returns
    (npix, chi, chiold, numer, denom, sum_weight)."""
    fitradsq = f32(radius * radius)
    chi = f32(0.0)
    numer = f32(0.0)
    denom = f32(0.0)
    sum_weight = f32(0.0)
    lowx = max(1, int(f32(x - radius)))
    lowy = max(1, int(f32(y - radius)))
    highx = min(nx, int(f32(x + radius)) + 1)
    highy = min(ny, int(f32(y + radius)) + 1)
    p1sq = f32(pars[0] * pars[0])
    p2sq = f32(pars[1] * pars[1])
    npix = 0
    for iy in range(lowy, highy + 1):
        dy = f32(f32(iy) - y)
        dysq = f32(dy * dy)
        for ix in range(lowx, highx + 1):
            pixval = subim[iy - 1, ix - 1]
            if pixval < datamin or pixval > datamax:
                continue
            dx = f32(f32(ix) - x)
            dxsq = f32(dx * dx)
            radsq = f32(f32(dxsq + dysq) / fitradsq)
            if f32(f32(1.0) - radsq) <= f32(2.0e-6):
                continue
            d1, dvdx, dvdy = dp_usepsf(function, dx, dy, height, pars, lut, npsf, nvl, nfe,
                                       xfrom, yfrom)
            deriv[0] = d1
            if f32(f32(rel_bright * d1) + sky) > datamax and it >= 3:
                continue
            if recenter:
                deriv[1] = f32(rel_bright * dvdx)
                deriv[2] = f32(rel_bright * dvdy)
            if fitsky:
                deriv[nterm - 1] = f32(1.0)
            d_pixval = f32(f32(pixval - sky) - f32(rel_bright * d1))
            pred = max(f32(0.0), f32(pixval - d_pixval))
            t1 = f32(pererr * pred)
            t2 = f32(peakerr * f32(pred - sky))
            sigmasq = f32(f32(f32(f32(pred / photadu) + read_noise) + f32(t1 * t1))
                          + f32(t2 * t2))
            if sigmasq <= f32(0.0):
                continue
            sigma = f32(math.sqrt(np.float64(sigmasq)))
            relerr = abs(f32(d_pixval / sigma))
            weight = f32(f32(5.0) / f32(f32(5.0) + f32(radsq / f32(f32(1.0) - radsq))))
            rhosq = f32(f32(dxsq / p1sq) + f32(dysq / p2sq))
            if rhosq <= f32(36.0):
                rhosq = f32(f32(0.6931472) * rhosq)
                dfdsig = f32(math.exp(np.float64(-rhosq)) * np.float64(f32(rhosq - f32(1.0))))
                numer = f32(numer + f32(f32(dfdsig * d_pixval) / sigmasq))
                denom = f32(denom + f32(f32(dfdsig * dfdsig) / sigmasq))
            chi = f32(chi + f32(weight * relerr))
            sum_weight = f32(sum_weight + weight)
            weight = f32(weight / sigmasq)
            if clip:
                r = f32(relerr / f32(cliprange * chiold))
                # pow_ri, in double, as libf2c raises a REAL to an INTEGER.
                p = 1.0
                b = np.float64(r)
                e = clipexp
                while e > 0:
                    if e & 1:
                        p *= b
                    e >>= 1
                    if e:
                        b *= b
                weight = f32(np.float64(weight) / (1.0 + p))
            for i in range(nterm):
                resid[i] = f32(resid[i] + f32(f32(d_pixval * deriv[i]) * weight))
                for j in range(nterm):
                    normal[j, i] = f32(normal[j, i] + f32(f32(deriv[i] * deriv[j]) * weight))
            npix += 1
    if sum_weight > f32(nterm):
        chi = f32(np.float64(f32(f32(1.2533141) * chi))
                  / math.sqrt(np.float64(f32(sum_weight * f32(sum_weight - f32(nterm))))))
        chiold = f32(f32(f32(f32(sum_weight - f32(3.0)) * chi) + f32(3.0)) / sum_weight)
    else:
        chi = f32(1.0)
        chiold = f32(1.0)
    return npix, chi, chiold, numer, denom, sum_weight


@jit
def _pkfit(subim, nx, ny, radius, x, y, dx, dy, rel_bright, sky, recenter, fitsky, nterm,
           maxiter, photadu, readnoise, flaterr, proferr, datamin, datamax, cliprange,
           clipexp, function, pars, lut, npsf, nvl, nfe, height):
    """dp_pkfit. Returns (ier, x, y, rel_bright, sky, errmag, chi, sharp, iter)."""
    clamp = np.ones(nterm, dtype=np.float32)
    oldresult = np.zeros(nterm, dtype=np.float32)
    normal = np.zeros((nterm, nterm), dtype=np.float32)
    resid = np.zeros(nterm, dtype=np.float32)
    result = np.zeros(nterm, dtype=np.float32)
    deriv = np.zeros(nterm, dtype=np.float32)
    chiold = f32(1.0)
    sharp = INDEFR
    clip = False
    errmag = f32(0.0)
    chi = f32(0.0)
    t = f32(readnoise / photadu)
    ronoise = f32(t * t)
    pererr = f32(f32(0.01) * flaterr)
    peakerr = f32(f32(f32(0.01) * proferr) / f32(pars[0] * pars[1]))
    wcrit = MAX_REAL
    it = 1
    while it <= maxiter:
        for i in range(nterm):
            resid[i] = f32(0.0)
            for j in range(nterm):
                normal[i, j] = f32(0.0)
        if it >= 15:
            wcrit = f32(0.5)
        elif it >= 10:
            wcrit = f32(0.6667)
        elif it >= 5:
            wcrit = f32(1.0)
        else:
            wcrit = MAX_REAL
        npix, chi, chiold, numer, denom, sw = _fitbuild(
            subim, nx, ny, radius, x, y, dx, dy, rel_bright, sky, chiold, clip, it, normal,
            resid, deriv, nterm, recenter, fitsky, photadu, ronoise, pererr, peakerr,
            datamin, datamax, cliprange, clipexp, function, pars, lut, npsf, nvl, nfe,
            height)
        if npix < 4:
            return PKERR_NOPIX, x, y, rel_bright, sky, errmag, chi, sharp, it
        if invers(normal, nterm) != 0:
            return PKERR_SINGULAR, x, y, rel_bright, sky, errmag, chi, sharp, it
        for i in range(nterm):
            if normal[i, i] <= f32(0.0):
                return PKERR_SINGULAR, x, y, rel_bright, sky, errmag, chi, sharp, it
        mvmul(normal, nterm, resid, result)
        for i in range(nterm):
            if f32(oldresult[i] * result[i]) < f32(0.0):
                clamp[i] = f32(f32(0.5) * clamp[i])
            else:
                clamp[i] = min(f32(1.0), f32(f32(1.1) * clamp[i]))
            oldresult[i] = result[i]
        r0 = result[0]
        m = max(f32(r0 / f32(f32(5.25) * rel_bright)), f32(-r0 / f32(f32(0.84) * rel_bright)))
        rel_bright = f32(rel_bright + f32(r0 / f32(f32(1.0) + f32(m / clamp[0]))))
        if rel_bright < f32(1.0e-5):
            return PKERR_FAINT, x, y, rel_bright, sky, errmag, chi, sharp, it
        if recenter:
            x = f32(x + f32(result[1] / f32(f32(1.0) + f32(abs(result[1])
                                                           / f32(f32(0.4) * clamp[1])))))
            y = f32(y + f32(result[2] / f32(f32(1.0) + f32(abs(result[2])
                                                           / f32(f32(0.4) * clamp[2])))))
        if fitsky:
            noise = f32(math.sqrt(np.float64(f32(abs(f32(sky / photadu)) + ronoise))))
            lim = f32(f32(3.0) * noise)
            sky = f32(sky + max(f32(-lim), min(result[nterm - 1], lim)))
        if it <= 1:
            it += 1
            continue
        redo = False
        errmag = f32(np.float64(chiold) * math.sqrt(np.float64(normal[0, 0])))
        if clip:
            if abs(r0) > max(f32(f32(0.05) * errmag), f32(f32(0.0001) * rel_bright)):
                redo = True
            else:
                if recenter and max(abs(result[1]), abs(result[2])) > f32(0.001):
                    redo = True
                if fitsky and abs(result[nterm - 1]) > f32(f32(1.0e-4) * sky):
                    redo = True
        else:
            if abs(r0) > max(errmag, f32(f32(0.002) * rel_bright)):
                redo = True
            else:
                if recenter and max(abs(result[1]), abs(result[2])) > f32(0.02):
                    redo = True
                if fitsky and abs(result[nterm - 1]) > f32(f32(1.0e-4) * sky):
                    redo = True
        if redo:
            it += 1
            continue
        if it < maxiter and not clip:
            if clipexp > 0:
                clip = True
            for i in range(nterm):
                oldresult[i] = f32(0.0)
                clamp[i] = max(clamp[i], f32(0.25))
            it += 1
            continue
        sharp = f32(f32(f32(f32(f32(1.4427) * pars[0]) * pars[1]) * numer)
                    / f32(f32(height * rel_bright) * denom))
        if sharp <= f32(-99.99) or sharp >= f32(99.99):
            sharp = INDEFR
        break
    if it > maxiter:
        it -= 1
    if f32(errmag / rel_bright) >= wcrit:
        return PKERR_FAINT, x, y, rel_bright, sky, errmag, chi, sharp, it
    return PKERR_OK, x, y, rel_bright, sky, errmag, chi, sharp, it


def pkfit(psf, fp: FitPars, subim, radius, x, y, dx, dy, rel_bright, sky):
    """dp_pkfit on a subraster (pixel (i, j), 1-based, is subim[j-1, i-1])."""
    nterm = (3 if fp.recenter else 1) + (1 if fp.fitsky else 0)
    datamin = -MAX_REAL if fp.datamin is None else f32(fp.datamin)
    datamax = MAX_REAL if fp.datamax is None else f32(fp.datamax)
    return _pkfit(np.ascontiguousarray(subim, dtype=f32), subim.shape[1], subim.shape[0],
                  f32(radius), f32(x), f32(y), f32(dx), f32(dy), f32(rel_bright), f32(sky),
                  fp.recenter, fp.fitsky, nterm, int(fp.maxiter), f32(fp.epadu),
                  f32(fp.readnoise), f32(fp.flaterr), f32(fp.proferr), datamin, datamax,
                  f32(fp.cliprange), int(fp.clipexp), psf.function, psf.pars, psf.lut,
                  psf.size, psf.nvltable, psf.nfextable, psf.height)


def gsubrast(img, x, y, radius):
    """dp_gsubrast: (subraster, lowx, lowy) of the pixels within radius, or None."""
    nrows, ncols = img.shape
    lowx = max(1, int(f32(f32(x) - f32(radius))) + 1)
    lowy = max(1, int(f32(f32(y) - f32(radius))) + 1)
    nx = min(int(f32(f32(x) + f32(radius))), ncols) - lowx + 1
    ny = min(int(f32(f32(y) + f32(radius))), nrows) - lowy + 1
    if nx < 1 or ny < 1:
        return None
    return img[lowy - 1:lowy - 1 + ny, lowx - 1:lowx - 1 + nx], lowx, lowy


@dataclass
class PeakStar:
    id: int
    x: np.float32
    y: np.float32
    mag: np.float32
    merr: np.float32
    sky: np.float32
    niter: int
    chi: np.float32
    sharp: np.float32
    ier: int


@dataclass
class PeakRun:
    stars: list = field(default_factory=list)
    messages: list = field(default_factory=list)


def _f(v, fmt):
    from .text import fprintf, real

    return fprintf(fmt, real(v))


def peakphot(img, phot, psf, fp: FitPars, fitrad, psfrad) -> PeakRun:
    """dp_peakphot: every star of the list, in its order."""
    out = PeakRun()
    say = out.messages
    radius = min(f32(fitrad), f32(psfrad))
    img = np.ascontiguousarray(img, dtype=f32)
    for k in range(len(phot)):
        sid = int(phot.id[k])
        x, y, sky, mag = phot.x[k], phot.y[k], phot.sky[k], phot.mag[k]
        say.append(f"Star: {sid:5d} X:{_f(x, '%9.2f')} Y:{_f(y, '%9.2f')} "
                   f"Mag:{_f(mag, '%9.2f')} Sky:{_f(sky, '%9.2f')}")
        if x == INDEFR or y == INDEFR:
            say.append(f"\tWarning: X and/or Y for star {sid} are undefined")
            continue
        sub = gsubrast(img, x, y, radius)
        if sub is None:
            say.append(f"\tWarning: Cannot read in image data for star {sid}")
            continue
        subim, lowx, lowy = sub
        xold, yold = x, y
        errmag = chi = sharp = INDEFR
        niter = 0
        if sky == INDEFR:
            ier = PKERR_INDEFSKY
        else:
            xs = f32(f32(x - f32(lowx)) + f32(1.0))
            ys = f32(f32(y - f32(lowy)) + f32(1.0))
            dx = f32(f32(f32(xold - f32(1.0)) / psf.psfx) - f32(1.0))
            dy = f32(f32(f32(yold - f32(1.0)) / psf.psfy) - f32(1.0))
            if mag == INDEFR:
                mag = f32(psf.psfmag + DELTA_MAG)
            rel = psf.relbright(mag)
            ier, xs, ys, rel, sky, errmag, chi, sharp, niter = pkfit(
                psf, fp, subim, radius, xs, ys, dx, dy, rel, sky)
            x = f32(f32(xs + f32(lowx)) - f32(1.0))
            y = f32(f32(ys + f32(lowy)) - f32(1.0))
        if ier != PKERR_OK:
            mag = errmag = chi = sharp = INDEFR
            niter = 0
            say.append({PKERR_INDEFSKY: f"\tWarning: The sky value for star {sid} is "
                                        "undefined",
                        PKERR_NOPIX: f"\tWarning: Too few pixels to fit star {sid}",
                        PKERR_SINGULAR: f"\tWarning: Singular matrix computed for star "
                                        f"{sid}",
                        PKERR_FAINT: f"\tWarning: Star {sid} too faint"}[ier])
        else:
            mag = f32(np.float64(psf.psfmag) - 2.5 * math.log10(np.float64(rel)))
            errmag = f32(f32(f32(1.085736) * errmag) / rel)
            if errmag >= f32(2.0):
                errmag = INDEFR
            say.append(f"\tFIT:  Star: {sid:5d} X:{_f(x, '%9.2f')} Y:{_f(y, '%9.2f')} "
                       f"Mag:{_f(mag, '%9.2f')} Sky ={_f(sky, '%8.2f')}")
        out.stars.append(PeakStar(sid, x, y, mag, errmag, sky, niter, chi, sharp, ier))
    return out


PK_BANNER = ("#\n"
             "#N%4tID%10tXCENTER%20tYCENTER%30tMAG%42tMERR%56tMSKY%71tNITER%80t\\\n"
             "#U%4t##%10tpixels%20tpixels%30tmagnitudes%42tmagnitudes%56tcounts%71t##%80t\\\n"
             "#F%4t%%-9d%10t%%-10.3f%20t%%-10.3f%30t%%-12.3f%42t%%-14.3f%56t%%-15.7g%71t"
             "%%-6d%80t \n"
             "#\n"
             "#N%12tSHARPNESS%24tCHI%36tPIER%42tPERROR%80t\\\n"
             "#U%12t##%24t##%36t##%42tperrors%80t\\\n"
             "#F%12t%%-23.3f%24t%%-12.3f%36t%%-6d%42t%%-13s%80t \n"
             "#\n")


def record(s: PeakStar) -> str:
    """dp_xpkwrite."""
    from .text import fprintf, real

    return (fprintf("%-9d%10t%-10.3f%20t%-10.3f%30t%-12.3f%42t%-14.3f%56t%-15.7g%71t"
                    "%-6d%80t\\\n", s.id, real(s.x), real(s.y), real(s.mag), real(s.merr),
                    real(s.sky), s.niter)
            + fprintf("%12t%-12.3f%24t%-12.3f%36t%-6d%42t%-13.13s%80t \n", real(s.sharp),
                      real(s.chi), s.ier, PERROR[s.ier]))


def header(names: dict, fp: FitPars, scale, psfrad, fitrad, psfmag, observed: dict) -> str:
    """dp_xpeakpars and dp_xnewpeak: the #K block and the banner."""
    from . import text

    rej = names.get("rejfile")
    out = (text.who("peak") + text.sparam("IMAGE", text.name(names["image"]), "imagename")
           + text.sparam("PHOTFILE", text.name(names["photfile"]), "filename")
           + text.sparam("PSFIMAGE", text.name(names["psfimage_given"]), "imagename")
           + text.sparam("PEAKFILE", text.name(names["peakfile"]), "filename")
           + text.sparam("REJFILE", text.name(rej) if rej else '""', "filename")
           + text.rparam("SCALE", scale, "units/pix")
           + text.rparam("DATAMIN", fp.datamin, "counts")
           + text.rparam("DATAMAX", fp.datamax, "counts")
           + text.rparam("GAIN", fp.epadu, "e-/adu")
           + text.rparam("READNOISE", fp.readnoise, "electrons")
           + text.sparam("OTIME", observed.get("otime", "INDEF"), "timeunit")
           + text.rparam("XAIRMASS", observed.get("xairmass"), "number")
           + text.sparam("IFILTER", observed.get("ifilter", "INDEF"), "filter")
           + text.bparam("RECENTER", fp.recenter, "switch")
           + text.bparam("FITSKY", fp.fitsky, "switch")
           + text.rparam("PSFRAD", psfrad, "scaleunit")
           + text.rparam("FITRAD", fitrad, "scaleunit")
           + text.rparam("PSFMAG", psfmag, "magnitudes")
           + text.iparam("MAXITER", fp.maxiter, "number")
           + text.rparam("FLATERROR", fp.flaterr, "percentage")
           + text.rparam("PROFERROR", fp.proferr, "percentage")
           + text.iparam("CLIPEXP", fp.clipexp, "number")
           + text.rparam("CLIPRANGE", fp.cliprange, "sigma"))
    return out + text.banner(PK_BANNER)


def write(names: dict, run: PeakRun, head: str):
    """The .pk file and, when one is named, the .prj of the stars that failed."""
    from pathlib import Path

    rej = names.get("rejfile")
    good = head + "".join(record(s) for s in run.stars if not (rej and s.ier != PKERR_OK))
    Path(names["peakfile"]).write_text(good, encoding="utf-8")
    outs = [Path(names["peakfile"])]
    if rej:
        bad = head + "".join(record(s) for s in run.stars if s.ier != PKERR_OK)
        Path(rej).write_text(bad, encoding="utf-8")
        outs.append(Path(rej))
    return outs
