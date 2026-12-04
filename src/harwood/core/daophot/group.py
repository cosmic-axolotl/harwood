"""group: the stars that overlap gathered into groups -- group/dpmkgroup.x (dp_mkgroup,
dp_gpfix, dp_gaccum, dp_gchkstar, dp_gswap2), dpsmpsf.x and dpwrtgroup.x.

Two stars share a group when they lie within psfrad + fitrad + 1 pixels of each other
and, beyond fitrad + 1, when the brighter one's light at the fainter one's fitting
radius is above critsnratio times the noise there; a group takes in, star by star,
every star near any of its own. The stars come in order of y. A star with no
magnitude gets one from the PSF fitted to its pixels within fitrad.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..jit import jit
from .numerics import quick
from .peak import gsubrast
from .profile import dp_usepsf

f32 = np.float32
INDEFR = f32(1.6e38)
MAX_REAL = f32(3.402823e38)


# ------------------------------------------------------------------ dp_smpsf

@jit
def _isctr(i, j):
    if i > 0:
        s = 1
    elif i < 0:
        s = 3
    else:
        s = 1 if j <= 0 else 3
    if j > 0:
        s += 1
    elif j == 0 and i > 0:
        s = 2
    return s


@jit
def smpsf(lut, nvl, nfe):
    """dp_smpsf: the tables beyond 4 half-pixels from the centre replaced, ring by ring
    and quadrant by quadrant, by their mean less the highest and the lowest."""
    size = lut.shape[-1]
    icenter = (size + 1) // 2
    rmax = f32(f32(0.7071068) * f32(size - 1))
    irmax = int(f32(rmax + f32(1.0e-5)))
    for k in range(nvl + nfe):
        s = np.zeros((irmax + 1, 4), dtype=np.float32)
        hi = np.full((irmax + 1, 4), -MAX_REAL, dtype=np.float32)
        lo = np.full((irmax + 1, 4), MAX_REAL, dtype=np.float32)
        n = np.zeros((irmax + 1, 4), dtype=np.int64)
        for j in range(1, size + 1):
            idy = j - icenter
            dysq = f32(idy * idy)
            for i in range(1, size + 1):
                idx = i - icenter
                r = f32(math.sqrt(np.float64(f32(f32(idx * idx) + dysq))))
                if r > rmax:
                    continue
                ir = int(f32(r + f32(1.0e-5)))
                if ir < 4:
                    continue
                q = _isctr(idx, idy) - 1
                v = lut[k, j - 1, i - 1]
                s[ir, q] = f32(s[ir, q] + v)
                if v > hi[ir, q]:
                    hi[ir, q] = v
                if v < lo[ir, q]:
                    lo[ir, q] = v
                n[ir, q] += 1
        for ir in range(4, irmax + 1):
            for q in range(4):
                if n[ir, q] > 2:
                    s[ir, q] = f32(f32(f32(s[ir, q] - hi[ir, q]) - lo[ir, q])
                                   / f32(n[ir, q] - 2))
        for j in range(1, size + 1):
            idy = j - icenter
            dysq = f32(idy * idy)
            for i in range(1, size + 1):
                idx = i - icenter
                r = f32(math.sqrt(np.float64(f32(f32(idx * idx) + dysq))))
                if r > rmax:
                    continue
                ir = int(f32(r + f32(1.0e-5)))
                if ir < 4:
                    continue
                lut[k, j - 1, i - 1] = s[ir, _isctr(idx, idy) - 1]


# ------------------------------------------------------------------ dp_gpfix

@jit
def _gaccum(subim, nx, ny, lowx, lowy, x, y, sky, fitradsq, mingdata, maxgdata, function,
            pars, lut, npsf, nvl, nfe, height, psfx, psfy, psfmag):
    dxf = f32(f32(f32(x - f32(1.0)) / psfx) - f32(1.0))
    dyf = f32(f32(f32(y - f32(1.0)) / psfy) - f32(1.0))
    denom = f32(0.0)
    numer = f32(0.0)
    for k in range(1, ny + 1):
        for j in range(1, nx + 1):
            dx = f32(f32(lowx + j - 1) - x)
            dy = f32(f32(lowy + k - 1) - y)
            radsq = f32(f32(dx * dx) + f32(dy * dy))
            v = subim[k - 1, j - 1]
            if radsq >= fitradsq or v < mingdata or v > maxgdata:
                continue
            value, _, _ = dp_usepsf(function, dx, dy, height, pars, lut, npsf, nvl, nfe,
                                    dxf, dyf)
            radsq = f32(radsq / fitradsq)
            weight = f32(f32(5.0) / f32(f32(5.0) + f32(radsq / f32(f32(1.0) - radsq))))
            numer = f32(numer + f32(f32(weight * value) * f32(v - sky)))
            denom = f32(denom + f32(f32(weight * value) * value))
    if denom > f32(0.0) and numer > f32(0.0):
        return f32(np.float64(psfmag) - 2.5 * math.log10(np.float64(f32(numer / denom))))
    return INDEFR


def gpfix(img, x, y, sky, mag, psf, fitrad, datamin, datamax):
    """dp_gpfix: each star without a magnitude given one from the PSF; the brightest
    magnitude (INDEFR if none)."""
    fitradsq = f32(f32(fitrad) * f32(fitrad))
    lo = -MAX_REAL if datamin is None else f32(datamin)
    hi = MAX_REAL if datamax is None else f32(datamax)
    bright = MAX_REAL
    for i in range(len(x)):
        if x[i] == INDEFR or y[i] == INDEFR or sky[i] == INDEFR:
            continue
        if mag[i] == INDEFR:
            sub = gsubrast(img, x[i], y[i], fitrad)
            if sub is None:
                continue
            subim, lowx, lowy = sub
            m = _gaccum(np.ascontiguousarray(subim), subim.shape[1], subim.shape[0], lowx,
                        lowy, x[i], y[i], sky[i], fitradsq, lo, hi, psf.function, psf.pars,
                        psf.lut, psf.size, psf.nvltable, psf.nfextable, psf.height,
                        psf.psfx, psf.psfy, psf.psfmag)
            if m != INDEFR:
                mag[i] = m
        elif mag[i] < bright:
            bright = mag[i]
    return INDEFR if bright == MAX_REAL else bright


# ----------------------------------------------------------------- dp_mkgroup

@jit
def _relbright(psfmag, mag):
    return f32(math.pow(10.0, np.float64(f32(f32(0.4) * f32(psfmag - mag)))))


@jit
def _mkgroup(xs, ys, mags, skys, index, n, bright_mag, critovlap, read_noise, photadu,
             fitrad, psfrad, function, pars, lut, npsf, nvl, nfe, height, psfx, psfy,
             psfmag):
    """dp_mkgroup's loop. ys is the sorted y (moved with index); index[i] (1-based) the
    star at place i. Returns (group_size, number, maxgroup); group_size[first] is the
    size of the group that starts there."""
    group_size = np.zeros(n, dtype=np.int64)
    number = np.zeros(n + 1, dtype=np.int64)
    fitradsq = f32(f32(fitrad + f32(1.0)) * f32(fitrad + f32(1.0)))
    critsep = f32(f32(psfrad + fitrad) + f32(1.0))
    critsep_sq = f32(critsep * critsep)
    maxgroup = 0
    curr = 1
    first_unknown = 1
    xcurr = f32(0.0)
    ycurr = f32(0.0)
    while curr <= n:
        first = curr
        nin = 1
        first_unknown += 1
        while curr < first_unknown:
            cp = index[curr - 1]
            xcurr = xs[cp - 1]
            ycurr = ys[curr - 1]
            dxc = f32(f32(f32(xcurr - f32(1.0)) / psfx) - f32(1.0))
            dyc = f32(f32(f32(ycurr - f32(1.0)) / psfy) - f32(1.0))
            magcurr = mags[cp - 1]
            skycurr = skys[cp - 1]
            if magcurr == INDEFR or abs(f32(f32(0.4) * f32(psfmag - magcurr))) > f32(37.0):
                magcurr = bright_mag
            else:
                magcurr = _relbright(psfmag, magcurr)
            for i in range(first_unknown, n + 1):
                # dp_gchkstar
                deltax = MAX_REAL
                deltay = MAX_REAL
                radsq = f32(0.0)
                overlap = False
                if (xcurr == INDEFR or ycurr == INDEFR or ys[i - 1] == INDEFR
                        or xs[index[i - 1] - 1] == INDEFR):
                    overlap = False
                else:
                    deltay = f32(ys[i - 1] - ycurr)
                    deltax = f32(xs[index[i - 1] - 1] - xcurr)
                    radsq = f32(f32(deltax * deltax) + f32(deltay * deltay))
                    overlap = radsq <= critsep_sq
                if deltay > critsep:
                    break
                if not overlap:
                    continue
                crit = index[i - 1]
                magcrit = mags[crit - 1]
                skycrit = skys[crit - 1]
                dxk = f32(f32(f32(xs[crit - 1] - f32(1.0)) / psfx) - f32(1.0))
                dyk = f32(f32(f32(ys[i - 1] - f32(1.0)) / psfy) - f32(1.0))
                if critovlap > f32(1.0e-10) and radsq > fitradsq:
                    overlap = False
                    if (magcrit == INDEFR
                            or abs(f32(f32(0.4) * f32(psfmag - magcrit))) > f32(37.0)):
                        rel = bright_mag
                    else:
                        rel = _relbright(psfmag, magcrit)
                    radius = f32(math.sqrt(np.float64(radsq)))
                    ratio = f32(f32(radius - f32(fitrad + f32(1.0))) / radius)
                    deltax = f32(ratio * deltax)
                    deltay = f32(ratio * deltay)
                    if magcurr > rel:
                        v, _, _ = dp_usepsf(function, deltax, deltay, height, pars, lut,
                                            npsf, nvl, nfe, dxc, dyc)
                        rel = f32(magcurr * v)
                    else:
                        v, _, _ = dp_usepsf(function, f32(-deltax), f32(-deltay), height,
                                            pars, lut, npsf, nvl, nfe, dxk, dyk)
                        rel = f32(rel * v)
                    if skycurr != INDEFR and skycrit != INDEFR:
                        stand_err = f32(read_noise + f32(f32(f32(0.5) * f32(skycurr
                                                                            + skycrit))
                                                         / photadu))
                        if f32(rel * rel) >= f32(stand_err * critovlap):
                            overlap = True
                if overlap:
                    nin += 1
                    # dp_gswap2 (i, first_unknown)
                    yhold = ys[i - 1]
                    ihold = index[i - 1]
                    ll = i + first_unknown
                    for j in range(first_unknown, i):
                        k = ll - j
                        ys[k - 1] = ys[k - 2]
                        index[k - 1] = index[k - 2]
                    ys[first_unknown - 1] = yhold
                    index[first_unknown - 1] = ihold
                    first_unknown += 1
            curr += 1
        if nin > maxgroup:
            maxgroup = nin
        if xcurr != INDEFR and ycurr != INDEFR:
            number[nin] += 1
        group_size[first - 1] = nin
    return group_size, number, maxgroup


@dataclass
class Groups:
    """Each group's stars as indices (0-based) into the photometry list, in IRAF's
    order; the stars' magnitudes after dp_gpfix; IRAF's messages."""

    groups: list
    mag: np.ndarray
    ys: np.ndarray
    number: np.ndarray
    maxgroup: int
    messages: list = field(default_factory=list)


def mkgroup(img, phot, psf, fitrad, psfrad, critsnratio, readnoise, epadu, datamin,
            datamax) -> Groups:
    """dp_mkgroup on a photometry list and a PSF (whose tables it smooths, as IRAF
    does, on a copy). fitrad and psfrad in pixels, psfrad the PSF's."""
    n = len(phot)
    fitrad = min(f32(fitrad), f32(psfrad))
    xs = np.asarray(phot.x, dtype=f32).copy()
    ys = np.asarray(phot.y, dtype=f32).copy()
    mags = np.asarray(phot.mag, dtype=f32).copy()
    skys = np.asarray(phot.sky, dtype=f32).copy()
    bright = gpfix(img, xs, ys, skys, mags, psf, fitrad, datamin, datamax)
    index = np.zeros(n, dtype=np.int64)
    ysorted = ys.copy()
    quick(ysorted, n, index)
    bright = f32(1.0) if bright == INDEFR else _relbright(psf.psfmag, bright)
    lut = psf.lut.copy()
    if psf.nvltable + psf.nfextable > 0:
        smpsf(lut, psf.nvltable, psf.nfextable)
    critovlap = f32(f32(critsnratio) * f32(critsnratio))
    t = f32(f32(readnoise) / f32(epadu))
    gs, number, maxgroup = _mkgroup(
        xs, ysorted, mags, skys, index, n, bright, critovlap, f32(t * t), f32(epadu),
        fitrad, f32(psfrad), psf.function, psf.pars, lut, psf.size, psf.nvltable,
        psf.nfextable, psf.height, psf.psfx, psf.psfy, psf.psfmag)
    groups = []
    first = 1
    while first <= n:
        members = []
        for j in range(first, first + gs[first - 1]):
            k = index[j - 1]
            if xs[k - 1] == INDEFR or ysorted[j - 1] == INDEFR:
                break
            members.append(k - 1)
        groups.append((members, [ysorted[j - 1] for j in range(first, first + len(members))]))
        first += gs[first - 1]
    out = Groups(groups, mags, ysorted, number, int(maxgroup))
    say = out.messages
    say += [" Size of     Number of", "  group       groups", ""]
    nstars = ngroup = 0
    for i in range(1, maxgroup + 1):
        if number[i] <= 0:
            continue
        say.append(f"{i:8d}    {int(number[i]):9d}")
        nstars += i * int(number[i])
        ngroup += int(number[i])
    say += ["", f"Total of {nstars} stars in {ngroup} groups"]
    return out


GR_BANNER = ("#\n"
             "#N%4tGROUP%10tID%16tXCENTER%26tYCENTER%36tMAG%48tMSKY%80t\\\n"
             "#U%4t##%10t##%16tpixels%26tpixels%36tmagnitudes%48tcounts%80t\\\n"
             "#F%4t%%-9d%10t%%-6d%16t%%-10.3f%26t%%-10.3f%36t%%-12.3f%48t%%-15.7g%80t \n"
             "#\n")


def gr_row(group, idno, x, y, mag, sky) -> str:
    from .text import fprintf, real

    return fprintf("%-9d%10t%-6d%16t%-10.3f%26t%-10.3f%36t%-12.3f%48t%-15.7g%80t \n",
                   group, int(idno), real(x), real(y), real(mag), real(sky))


def header(names: dict, scale, datamin, datamax, epadu, readnoise, observed, psfrad,
           fitrad, psfmag, critsnratio, maxgroup) -> str:
    """dp_xggrppars and the banner."""
    from . import text

    return (text.who("group") + text.sparam("IMAGE", text.name(names["image"]), "imagename")
            + text.sparam("PHOTFILE", text.name(names["photfile"]), "filename")
            + text.sparam("PSFIMAGE", text.name(names["psfimage_given"]), "imagename")
            + text.sparam("GRPFILE", text.name(names["groupfile"]), "filename")
            + text.rparam("SCALE", scale, "units/pix")
            + text.rparam("DATAMIN", datamin, "counts")
            + text.rparam("DATAMAX", datamax, "counts")
            + text.rparam("GAIN", epadu, "number")
            + text.rparam("READNOISE", readnoise, "electrons")
            + text.sparam("OTIME", observed.get("otime", "INDEF"), "timeunit")
            + text.rparam("XAIRMASS", observed.get("xairmass"), "number")
            + text.sparam("IFILTER", observed.get("ifilter", "INDEF"), "filter")
            + text.rparam("PSFRAD", psfrad, "scaleunit")
            + text.rparam("FITRAD", fitrad, "scaleunit")
            + text.rparam("PSFMAG", psfmag, "magnitude")
            + text.rparam("CRITSNRATIO", critsnratio, "sigma")
            + text.iparam("MAXGROUP", maxgroup, "number")
            + text.banner(GR_BANNER))


def write(path, g: Groups, phot, head: str):
    from pathlib import Path

    out = head
    for ngroup, (members, ys) in enumerate(g.groups, start=1):
        for k, y in zip(members, ys, strict=True):
            out += gr_row(ngroup, phot.id[k], phot.x[k], y, g.mag[k], phot.sky[k])
    Path(path).write_text(out, encoding="utf-8")
    return Path(path)
