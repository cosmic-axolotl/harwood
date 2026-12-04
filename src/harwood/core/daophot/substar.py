"""substar and addstar: the PSF taken out of the image at each star, or put in at new
places with noise -- substar/dpsubstar.x, dprestars.x, dpgimbufr.x and
addstar/dpartstar.x, dpnaddstar.x, t_addstar.x.

substar walks the stars in order of y over a buffer of lines, as IRAF does; the
buffer's offset is in the last bit of each y, so it is kept. Its radius is always the
PSF's psfrad: dpsubstar.x asks DP_PSFSIZE of the main structure, where that slot holds
the (absent) allstar pointer, so the shrink to the look-up table's size never happens.

addstar uses IRAF's own generator (urand, three seeds drawn from the seed, one per
coordinate and one per pixel by (x + y) mod 3) and dp_nrml's rational approximation
of the normal deviate, so a seed gives IRAF's image.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..artdata import urand
from ..jit import jit
from .numerics import quick
from .peak import gsubrast
from .profile import dp_usepsf

f32 = np.float32
INDEFR = f32(1.6e38)
MAX_REAL = f32(3.402823e38)
EXPAND = 8


def _fmt(f, *v):
    from .text import fprintf

    return fprintf(f, *v)


def _r(v):
    from .text import real

    return real(v)


# ------------------------------------------------------------------ substar

@jit
def _sstar(data, x1, x2, y1, y2, xstar, ystar, psfradsq, rel_bright, dxfrom, dyfrom,
           maxgdata, function, pars, lut, npsf, nvl, nfe, height):
    """dp_sstar on the buffer (line y at data[y-1])."""
    for iy in range(y1, y2 + 1):
        dy = f32(f32(iy) - ystar)
        dysq = f32(dy * dy)
        for ix in range(x1, x2 + 1):
            if data[iy - 1, ix - 1] > maxgdata:
                continue
            dx = f32(f32(ix) - xstar)
            radsq = f32(f32(dx * dx) + dysq)
            if radsq >= psfradsq:
                if dx > f32(0.0):
                    break
                continue
            v, _, _ = dp_usepsf(function, dx, dy, height, pars, lut, npsf, nvl, nfe,
                                dxfrom, dyfrom)
            data[iy - 1, ix - 1] = f32(data[iy - 1, ix - 1] - f32(rel_bright * v))


@dataclass
class SubRun:
    image: np.ndarray
    messages: list = field(default_factory=list)
    nsub: int = 0


def substar(img, phot, psf, datamax=None, exclude=()) -> SubRun:
    """dp_substar. phot a PhotList (id, x, y, mag); exclude the ids of the exclude
    file, in its order; psf read with the task's psfrad."""
    out = np.array(img, dtype=f32)
    nrows, ncols = out.shape
    ids = np.array(phot.id, dtype=np.int64)
    xs = np.array(phot.x, dtype=f32)
    ys = np.array(phot.y, dtype=f32)
    mags = np.array(phot.mag, dtype=f32)
    say = []
    for idex in exclude:
        hit = np.nonzero(ids == idex)[0]
        if len(hit):
            s = hit[0]
            mags[s] = INDEFR
            say.append(_fmt("EXCLUDING   - Star:%5d X =%8.2f Y =%8.2f Mag =%8.2f\n",
                            int(ids[s]), _r(xs[s]), _r(ys[s]), _r(mags[s])).rstrip("\n"))
        else:
            say.append(f"EXCLUDING   - Star:{idex:5d} not found")
    pradius = f32(psf.psfrad)
    psfradsq = f32(pradius * pradius)
    maxgdata = MAX_REAL if datamax is None else f32(datamax)
    n = len(ids)
    index = np.zeros(n, dtype=np.int64)
    if n > 0:
        quick(ys, n, index)
    nline_buf = int(f32(EXPAND) * pradius)
    line1 = line2 = 0
    nstars = 0
    args = (psf.function, psf.pars, psf.lut, psf.size, psf.nvltable, psf.nfextable,
            psf.height)
    for i in range(n):
        o = index[i] - 1
        x, y, idn, mag = xs[o], ys[i], int(ids[o]), mags[o]
        dxf = f32(f32(f32(x - f32(1.0)) / psf.psfx) - f32(1.0))
        dyf = f32(f32(f32(y - f32(1.0)) / psf.psfy) - f32(1.0))
        if x == INDEFR or y == INDEFR or mag == INDEFR:
            say.append(_fmt("REJECTING   - Star:%5d X =%8.2f Y =%8.2f Mag =%8.2f\n", idn,
                            _r(x), _r(y), _r(mag)).rstrip("\n"))
            continue
        say.append(_fmt("SUBTRACTING - Star:%5d X =%8.2f Y =%8.2f Mag =%8.2f\n", idn,
                        _r(x), _r(y), _r(mag)).rstrip("\n"))
        lowy = max(1, int(f32(y - pradius)) + 1)
        highy = min(nrows, int(f32(y + pradius)))
        if highy > line2:
            line1 = max(1, lowy)
            line2 = min(line1 + nline_buf, nrows)
        yl = f32(f32(y - f32(line1)) + f32(1.0))
        y1 = max(1, int(f32(yl - pradius)) + 1)
        y2 = min(line2 - line1 + 1, int(f32(yl + pradius)))
        x1 = max(1, int(f32(x - pradius)) + 1)
        x2 = min(ncols, int(f32(x + pradius)))
        _sstar(out[line1 - 1:line2], x1, x2, y1, y2, x, yl, psfradsq, psf.relbright(mag),
               dxf, dyf, maxgdata, *args)
        nstars += 1
    say.append("")
    say.append(f"A total of {nstars} stars were subtracted out of a possible {n}")
    return SubRun(out, say, nstars)


# ------------------------------------------------------------------ addstar

@jit
def _nrml(p):
    """dp_nrml: a normal deviate from a uniform one."""
    sign = f32(-1.0)
    if p > f32(0.5):
        p = f32(p - f32(0.5))
        sign = f32(1.0)
    elif p <= f32(0.0):
        return f32(-1.0e20)
    t = f32(math.sqrt(math.log(np.float64(f32(f32(1.0) / f32(p * p))))))
    return f32(sign * f32(t - f32(f32(f32(2.30753) + f32(f32(0.27061) * t))
                                  / f32(f32(1.0) + f32(t * f32(f32(0.99229)
                                                               + f32(t * f32(0.04481))))))))


@jit
def _artone(sub, nx, ny, x, y, rel_bright, dxfrom, dyfrom, psfradsq, gain, seeds,
            function, pars, lut, npsf, nvl, nfe, height):
    """dp_artone, seeds a (3, 2) array of urand states."""
    for iy in range(1, ny + 1):
        dy = f32(f32(iy) - y)
        dysq = f32(dy * dy)
        for ix in range(1, nx + 1):
            dx = f32(f32(ix) - x)
            if f32(f32(dx * dx) + dysq) < psfradsq:
                v, _, _ = dp_usepsf(function, dx, dy, height, pars, lut, npsf, nvl, nfe,
                                    dxfrom, dyfrom)
                value = f32(rel_bright * v)
                err = urand(seeds[(ix + iy) % 3])
                err = f32(math.sqrt(np.float64(max(f32(0.0), f32(value / gain))))
                          * np.float64(_nrml(err)))
                sub[iy - 1, ix - 1] = f32(f32(sub[iy - 1, ix - 1] + value) + err)


def seed3(seed: int):
    """dp_seed3: the three seeds, each a urand state."""
    idum = np.array([max(1, int(seed)), 0], dtype=np.int64)
    seeds = np.zeros((3, 2), dtype=np.int64)
    for k in range(3):
        seeds[k, 0] = int(f32(f32(524288.0) * urand(idum))) + 1
    return seeds


@dataclass
class AddRun:
    image: np.ndarray
    rows: list = field(default_factory=list)       # (id, x, y, mag)
    messages: list = field(default_factory=list)


def addstar(img, psf, gain, seeds, nstar=100, minmag=None, maxmag=None, stars=None,
            offset=0, psfrad=None) -> AddRun:
    """dp_artstar. stars, when given, a list of (id or 0, x, y, mag) read from the
    input file; otherwise nstar stars at random between minmag and maxmag. seeds from
    seed3, advanced in place (so several images in a row continue the sequence)."""
    out = np.array(img, dtype=f32)
    nrows, ncols = out.shape
    rad = f32(psf.psfrad if psfrad is None else psfrad)
    if psf.size == 0:
        radius = rad
    else:
        radius = min(rad, f32(f32(f32(f32(psf.size - 1) / f32(2.0)) - f32(1.0)) / f32(2.0)))
    psfradsq = f32(radius * radius)
    xwide = f32(f32(ncols) - f32(1.0))
    ywide = f32(f32(nrows) - f32(1.0))
    args = (psf.function, psf.pars, psf.lut, psf.size, psf.nvltable, psf.nfextable,
            psf.height)
    run = AddRun(out)
    i = 1
    k = 0
    while True:
        if stars is None:
            x = f32(f32(1.0) + f32(urand(seeds[0]) * xwide))
            y = f32(f32(1.0) + f32(urand(seeds[1]) * ywide))
            mwide = f32(f32(maxmag) - f32(minmag))
            mag = f32(f32(minmag) + f32(urand(seeds[2]) * mwide))
            idn = i + offset
            if i > nstar:
                break
        else:
            if k >= len(stars):
                break
            iid, x, y, mag = stars[k]
            k += 1
            x, y, mag = f32(x), f32(y), f32(mag)
            idn = i + offset if iid == 0 else int(iid)
        i += 1
        dxf = f32(f32(f32(x - f32(1.0)) / psf.psfx) - f32(1.0))
        dyf = f32(f32(f32(y - f32(1.0)) / psf.psfy) - f32(1.0))
        got = gsubrast(out, x, y, radius)
        if got is None:
            run.messages.append(_fmt("    Star: %d - X: %6.2f  Y: %6.2f  Mag: %7.3f off "
                                     "image\n", idn, _r(x), _r(y), _r(mag)).rstrip("\n"))
            continue
        run.messages.append(_fmt("    Added Star: %d - X: %6.2f  Y: %6.2f  Mag: %7.3f\n",
                                 idn, _r(x), _r(y), _r(mag)).rstrip("\n"))
        run.rows.append((idn, x, y, mag))
        sub, lowx, lowy = got
        ny, nx = sub.shape
        _artone(sub, nx, ny, f32(f32(x - f32(lowx)) + f32(1.0)),
                f32(f32(y - f32(lowy)) + f32(1.0)), psf.relbright(mag), dxf, dyf, psfradsq,
                f32(gain), seeds, *args)
    return run


def read_simple(path):
    """dp_gcoords: lines of x y mag [id]; shorter lines skipped."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        vals = []
        for tok in parts[:4]:
            try:
                vals.append(float(tok))
            except ValueError:
                break
        if len(vals) < 3:
            continue
        idn = int(vals[3]) if len(vals) >= 4 else 0
        rows.append((idn, vals[0], vals[1], vals[2]))
    return rows


ADD_BANNER = ("#\n"
              "#N%4tID%10tXCENTER%20tYCENTER%30tMAG%80t\\\n"
              "#U%4t##%10tpixels%20tpixels%30tmagnitudes%80t\\\n"
              "#F%4t%%-9d%10t%%-10.3f%20t%%-10.3f%30t%%-12.3f%80t \n"
              "#\n")


def add_header(names: dict, scale, datamin, datamax, gain, readnoise, psfrad, fitrad,
               observed: dict) -> str:
    """dp_xgadppars and the banner (this one writes the USER card)."""
    from . import text

    return (text.who("addstar")
            + text.sparam("IMAGE", text.name(names["image"]), "imagename")
            + text.sparam("PHOTFILE", text.name(names.get("photfile") or ""), "filename")
            + text.sparam("PSFIMAGE", text.name(names["psfimage"]), "imagename")
            + text.sparam("ADDIMAGE", text.name(names["addimage"]), "imagename")
            + text.sparam("ADDFILE", text.name(names["addfile"]), "filename")
            + text.rparam("SCALE", scale, "units/pix")
            + text.rparam("DATAMIN", datamin, "counts")
            + text.rparam("DATAMAX", datamax, "counts")
            + text.rparam("GAIN", gain, "number")
            + text.rparam("READNOISE", readnoise, "electrons")
            + text.sparam("OTIME", observed.get("otime", "INDEF"), "timeunit")
            + text.rparam("XAIRMASS", observed.get("xairmass"), "number")
            + text.sparam("IFILTER", observed.get("ifilter", "INDEF"), "filter")
            + text.rparam("PSFRAD", psfrad, "scaleunit")
            + text.rparam("FITRAD", fitrad, "scaleunit")
            + text.banner(ADD_BANNER))


def add_record(row) -> str:
    from .text import fprintf, real

    idn, x, y, mag = row
    return fprintf("%4t%-6d%10t%-10.3f%20t%-10.3f%30t%-12.3f%80t \n", idn, real(x),
                   real(y), real(mag))
