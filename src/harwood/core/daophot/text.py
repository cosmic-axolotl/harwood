"""daophot's text output: the #K parameter cards (daolib/dpwparam.x), the PSF star and
group files of psf (psf/dppwselmer.x, dppwrtgrp.x), and the PSF image's header
(psf/dpwritepsf.x).

The PSF image's numbers are written as IRAF's imaddr writes them, "%0.7g": a task
that reads the PSF back -- allstar, nstar, peak, substar -- reads these figures, not
the single-precision values the fit held, and so does harwood's, so that its results
from harwood's PSF are IRAF's from IRAF's.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import getpass
import platform
import time
from pathlib import Path

import numpy as np

from ..apphot_text import fprintf
from ..iraffmt import printf

f32 = np.float32


def real(value):
    """A REAL for fprintf: None (printed INDEF) when it is INDEFR or not finite."""
    if value is None:
        return None
    v = float(value)
    if not np.isfinite(v) or abs(v) >= 1.0e38:
        return None
    return v


def rparam(keyword, value, units):
    return fprintf("#K%4t%-10.10s%14t = %17t%-23.7g%41t%-10.10s%52t%-10s\n",
                   keyword.upper(), real(value), units, "%-23.7g", "")


def iparam(keyword, value, units):
    return fprintf("#K%4t%-10.10s%14t = %17t%-23d%41t%-10.10s%52t%-10s\n",
                   keyword.upper(), int(value), units, "%-23d", "")


def bparam(keyword, value, units):
    return fprintf("#K%4t%-10.10s%14t = %17t%-23b%41t%-10.10s%52t%-10s\n",
                   keyword.upper(), bool(value), units, "%-23b", "")


def sparam(keyword, value, units):
    return fprintf("#K%4t%-10.10s%14t = %17t%-23.23s%41t%-10.10s%52t%-10s\n",
                   keyword.upper(), value, units, "%-23s", "")


def who(task: str) -> str:
    """The cards every daophot file starts with: who wrote it, where, when."""
    now = time.localtime()
    return (sparam("IRAF", "harwood", "version") + sparam("USER", getpass.getuser(), "name")
            + sparam("HOST", platform.node(), "computer")
            + sparam("DATE", time.strftime("%Y-%m-%d", now), "yyyy-mm-dd")
            + sparam("TIME", time.strftime("%H:%M:%S", now), "hh:mm:ss")
            + sparam("PACKAGE", "daophot", "name") + sparam("TASK", task, "name"))


def name(path) -> str:
    """dp_froot / dp_imroot: the file's name as given, without its directory."""
    return Path(str(path)).name if path else ""


# -------------------------------------------------------------- psf's files

def psf_grppars(names: dict, scale, psfrad, fitrad, observed: dict) -> str:
    """dp_pxgrppars: the #K block of psf's .pso and .psg."""
    pst = names.get("pstfile")
    return (who("psf") + sparam("IMAGE", name(names["image"]), "imagename")
            + sparam("PHOTFILE", name(names["photfile"]), "filename")
            + sparam("PSTFILE", name(pst) if pst else '""', "filename")
            + sparam("PSFIMAGE", name(names["psfimage_given"]), "imagename")
            + sparam("GRPSFILE", name(names["groupfile"]), "filename")
            + sparam("OPSTFILE", name(names["opstfile"]), "filename")
            + rparam("SCALE", scale, "units/pix")
            + sparam("OTIME", observed.get("otime", "INDEF"), "timeunit")
            + sparam("IFILTER", observed.get("ifilter", "INDEF"), "filter")
            + rparam("XAIRMASS", observed.get("xairmass"), "number")
            + rparam("PSFRAD", psfrad, "scaleunit") + rparam("FITRAD", fitrad, "scaleunit"))


PS_BANNER = ("#\n"
             "#N%4tID%10tXCENTER%20tYCENTER%30tMAG%42tMSKY%80t\\\n"
             "#U%4t##%10tpixels%20tpixels%30tmagnitudes%42tcounts%80t\\\n"
             "#F%4t%%-9d%10t%%-10.3f%20t%%-10.3f%30t%%-12.3f%42t%%-15.7g%80t \n"
             "#\n")
PS_DATA = "%-9d%10t%-10.3f%20t%-10.3f%30t%-12.3f%42t%-15.7g%80t \n"

PGR_BANNER = ("#\n"
              "#N%4tID%10tGROUP%16tXCENTER%26tYCENTER%36tMAG%48tMSKY%80t\\\n"
              "#U%4t##%10t##%16tpixels%26tpixels%36tmagnitudes%48tcounts%80t\\\n"
              "#F%4t%%-9d%10t%%-6d%16t%%-10.3f%26t%%-10.3f%36t%%-12.3f%48t%%-15.7g%80t \n"
              "#\n")
PGR_DATA = "%-9d%10t%-6d%16t%-10.3f%26t%-10.3f%36t%-12.3f%48t%-15.7g%80t \n"


def ps_row(id_, x, y, mag, sky) -> str:
    return fprintf(PS_DATA, int(id_), real(x), real(y), real(mag), real(sky))


def pgr_row(id_, group, x, y, mag, sky) -> str:
    return fprintf(PGR_DATA, int(id_), int(group), real(x), real(y), real(mag), real(sky))


def banner(template: str) -> str:
    """A #N/#U/#F block: its %% are literal, its %Nt columns are fprintf's, counted
    from the start of each line."""
    return "".join(fprintf(line + "\n") for line in template.split("\n")[:-1])


# ---------------------------------------------------------- the PSF image

def real_card(key: str, value) -> str:
    """imaddr: "%0.7g", INDEF for an undefined value, right-justified to column 30."""
    v = real(value)
    text = "INDEF" if v is None else printf(v, "g", 7)
    return f"{key[:8]:<8}= {text:>20}".ljust(80)


def int_card(key: str, value) -> str:
    return f"{key[:8]:<8}= {int(value):>20}".ljust(80)


def bool_card(key: str, value) -> str:
    return f"{key[:8]:<8}= {'T' if value else 'F':>20}".ljust(80)


def str_card(key: str, text: str) -> str:
    text = str(text).rstrip()[:68].replace("'", "''")
    return f"{key[:8]:<8}= '{text:<8}'".ljust(80)[:80]


def write_psf_image(path, lut, cards: list[str], overwrite=False) -> Path:
    """The PSF image: the tables as its planes (none, one, or nexp), the cards after
    the structural ones, in the order dp_writepsf adds them."""
    from astropy.io import fits

    path = Path(path)
    data = None
    if lut.size:
        data = np.asarray(lut[0] if lut.shape[0] == 1 else lut, dtype=">f4")
    hdu = fits.PrimaryHDU(data)
    for card in cards:
        hdu.header.append(fits.Card.fromstring(card), end=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    hdu.writeto(path, overwrite=overwrite, output_verify="ignore")
    return path
