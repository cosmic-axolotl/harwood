"""pstselect in batch: psf/t_pstselect.x, dpspstars.x (dp_gpstars, dp_pfstars).

The photometry list is sorted by magnitude (Stetson's quick; an undefined magnitude
sorts first and is never taken), then taken from the brightest down: a star is kept
if no star brighter than it -- taken or not -- lies within psfrad + fitrad + 2 pixels,
and if dp_addstar accepts it (not too near the edge, no low bad pixel or, unless
saturated stars are allowed, high one within fitrad), until maxnpsf are kept.

dp_addstar moves each star it accepts to the head of the list as it goes, so the
"brighter" stars a later one is compared with are those of the reordered list: ported
as it is.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import photlist, text
from .numerics import quick
from .psf import INDEFR, MAX_REAL, DaoPars, PsfBuilder

f32 = np.float32


@dataclass
class Selection:
    ids: list
    x: list
    y: list
    mag: list
    sky: list
    messages: list = field(default_factory=list)
    nread: int = 0


def select(image: np.ndarray, photfile, pars: DaoPars, maxnpsf: int) -> Selection:
    """dp_gpstars with dp_pfstars: the PSF stars, in the order they were taken."""
    phot = photlist.read(photfile)
    n = len(phot)
    mag = phot.mag.copy()
    mag[mag == INDEFR] = -MAX_REAL
    index = np.zeros(n, dtype=np.int64)
    quick(mag, n, index)
    order = index - 1
    phot.id = phot.id[order].copy()
    phot.x = phot.x[order].copy()
    phot.y = phot.y[order].copy()
    phot.sky = phot.sky[order].copy()
    phot.mag = mag
    b = PsfBuilder(image, phot, pars)
    radius = f32(f32(b.psfrad + b.fitrad) + f32(2.0))
    radsq = f32(radius * radius)
    lolimit = -MAX_REAL
    ap = b.ap
    npsf = 0
    if n > 0 and ap.mag[0] > lolimit and b.addstar(ap.x[0], ap.y[0], None, int(ap.id[0])):
        npsf = 1
    for istar in range(1, n):
        if npsf >= maxnpsf:
            break
        if ap.mag[istar] <= lolimit:
            continue
        omit = False
        for jstar in range(istar):
            dy2 = abs(f32(ap.y[jstar] - ap.y[istar]))
            if dy2 >= radius:
                continue
            dx = f32(ap.x[jstar] - ap.x[istar])
            if f32(f32(dx * dx) + f32(dy2 * dy2)) >= radsq:
                continue
            omit = True
            break
        if omit:
            continue
        if not b.addstar(ap.x[istar], ap.y[istar], None, int(ap.id[istar])):
            continue
        npsf += 1
    msgs = b.messages + ["", f"Total of {npsf} PSF stars selected"]
    return Selection([int(v) for v in ap.id[:npsf]], list(ap.x[:npsf]), list(ap.y[:npsf]),
                     list(ap.mag[:npsf]), list(ap.sky[:npsf]), msgs, n)


def header_of(photfile) -> str:
    """dp_apheader: the photometry file's comment lines up to its first #N, copied."""
    out = []
    with open(photfile, encoding="utf-8", errors="replace") as handle:
        first = True
        for line in handle:
            if first and line.startswith("# %ECSV"):
                return ""          # harwood's own table: nothing IRAF would recognise
            first = False
            if not line.startswith("#") or line.startswith("#N"):
                break
            out.append(line if line.endswith("\n") else line + "\n")
    return "".join(out)


def write(path, sel: Selection, photfile, image_given: str, maxnpsf: int, pars: DaoPars):
    """The .pst file: the photometry file's header, pstselect's parameters, the stars."""
    out = header_of(photfile)
    out += (text.sparam("IMAGE", text.name(image_given), "imagename")
            + text.iparam("MAXNPSF", maxnpsf, "number")
            + text.rparam("NEWSCALE", pars.scale, "units")
            + text.rparam("PSFRAD", pars.psfrad, "scaleunit")
            + text.rparam("FITRAD", pars.fitrad, "scaleunit"))
    out += text.banner(text.PS_BANNER)
    for i in range(len(sel.ids)):
        out += text.ps_row(sel.ids[i], sel.x[i], sel.y[i], sel.mag[i], sel.sky[i])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(out, encoding="utf-8")
    return path
