"""The photometry lists daophot reads: dp_wgetapert (daolib/dpgetapert.x) and the PSF
star lists of dp_rpstars.

IRAF's text files are read by field name -- ID, XCENTER, YCENTER, MSKY and MAG[1] for
phot's output, MAG for daophot's own (.pst, .als, .nst, .pk, .grp) -- and harwood's
ECSV by its names (id, x, y, msky, mag or the first aperture's mag_<r>). Values are
stored as IRAF stores them, in single precision, with INDEF as INDEFR.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .psf import INDEFR, PhotList

f32 = np.float32


def _column(table, *names):
    for name in names:
        if name in table.colnames:
            return table[name]
    return None


def _real(column, n):
    if column is None:
        return np.full(n, INDEFR, dtype=f32)
    data = np.ma.asarray(column)
    values = np.ma.filled(data.astype(float), np.nan)
    out = np.where(np.isfinite(values), values, np.nan).astype(f32)
    out[~np.isfinite(out)] = INDEFR
    return out


def read(path: str | Path, mag_names=("MAG", "MAG1", "MAG[1]"), groups: bool = False):
    """The file's id, x, y, magnitude and sky, rows whose id is undefined dropped (as
    dp_gtabphot drops them). With groups, (the list, each row's GROUP)."""
    from astropy.table import Table

    path = Path(path)
    with open(path, encoding="utf-8", errors="replace") as handle:
        first = handle.readline()
    if first.startswith("# %ECSV"):
        t = Table.read(str(path), format="ascii.ecsv")
        mags = [c for c in t.colnames if re.fullmatch(r"mag(_[0-9.eE+-]+)?", c)]
        mags.sort(key=lambda c: float(c[4:]) if "_" in c else -1.0)
        ids = _column(t, "id", "ID")
        x, y = _column(t, "x", "xcenter", "XCENTER"), _column(t, "y", "ycenter", "YCENTER")
        mag = t[mags[0]] if mags else _column(t, "MAG")
        sky = _column(t, "msky", "MSKY")
    else:
        t = Table.read(str(path), format="ascii.daophot")
        ids = _column(t, "ID")
        x, y = _column(t, "XCENTER"), _column(t, "YCENTER")
        mag = _column(t, *mag_names)
        sky = _column(t, "MSKY")
    n = len(t)
    if x is None or y is None:
        raise ValueError(f"{path}: no XCENTER and YCENTER columns")
    if ids is None:
        idv = np.arange(1, n + 1)
        keep = np.ones(n, bool)
    else:
        raw = np.ma.asarray(ids)
        keep = ~np.ma.getmaskarray(raw)
        idv = np.ma.filled(raw, 0).astype(int)
    out = PhotList(idv[keep].copy(), _real(x, n)[keep].copy(), _real(y, n)[keep].copy(),
                   _real(mag, n)[keep].copy(), _real(sky, n)[keep].copy())
    if not groups:
        return out
    g = _column(t, "GROUP", "group")
    if g is None:
        raise ValueError(f"{path}: no GROUP column; is it group's output?")
    return out, np.ma.filled(np.ma.asarray(g), 0).astype(int)[keep].copy()
