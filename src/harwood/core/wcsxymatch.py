"""IRAF's wcsxymatch (images.immatch): a grid of points, or a list of world
coordinates, in a reference image, and the same points in an input image
through the two world coordinate systems -- the matched list geomap fits.

From iraf-community 2.18, pkg/images/immatch/src/wcsmatch/t_wcsxymatch.x and
pkg/images/lib/rgxymatch.x. As IRAF:

- the grid spans the reference image (or xmin..ymax, clipped to it), nx by ny,
  each step added to the last;
- when a WCS is missing or cannot be inverted the input coordinates are the
  reference's -- a grid over the input image -- with a warning in the file;
- world coordinates are written %11.1H and %11.1h for RA and DEC, the axis's
  format attribute when there is one, %10.7g otherwise.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import imwcs, iraffmt
from .apphot_text import fprintf
from .mwctran import sctran

AXEQUAL, AXSWITCHED, AXNOTEQUAL = 1, 2, 3


@dataclass
class Frame:
    name: str
    shape: tuple            # IM_LEN(1), IM_LEN(2)...
    mw: imwcs.Mwcs | None


def open_frame(name: str, header, what: str) -> Frame:
    ndim = int(header.get("NAXIS", 0))
    if ndim > 2:
        raise ValueError(f"The {what} image must be 1D or 2D")
    shape = tuple(int(header.get(f"NAXIS{i}", 1)) for i in range(1, ndim + 1))
    try:
        mw = imwcs.loadim(header)
        if mw.ndim != ndim:
            mw = None
    except imwcs.MwcsError:
        mw = None
    return Frame(name, shape, mw)


def grid(nx, ny, x1, x2, y1, y2):
    """rg_rxyl."""
    xstep = 0.0 if nx == 1 else (x2 - x1) / (nx - 1)
    ystep = 0.0 if ny == 1 else (y2 - y1) / (ny - 1)
    xl, yl = [], []
    y = y1
    for _ in range(ny):
        x = x1
        for _ in range(nx):
            xl.append(x)
            yl.append(y)
            x = x + xstep
        y = y + ystep
    return xl, yl


def xytoxy(mw, xl, yl, inwcs, outwcs):
    """rg_xytoxy: (ct or None, xw, yw)."""
    ct = None
    if mw is not None:
        try:
            ct = sctran(mw, inwcs, outwcs, [1, 2] if mw.ndim >= 2 else [1])
        except (imwcs.MwcsError, ValueError, ZeroDivisionError, OverflowError,
                __import__("numpy").linalg.LinAlgError):
            ct = None
    if ct is None:
        return None, list(xl), list(yl)
    xw, yw = [], []
    try:
        if mw.ndim == 2:
            for x, y in zip(xl, yl, strict=True):
                a, b = ct.c2(x, y)
                xw.append(a)
                yw.append(b)
        else:
            for x, y in zip(xl, yl, strict=True):
                xw.append(ct.c1(x))
                yw.append(y)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None, list(xl), list(yl)
    return ct, xw, yw


def read_xy(text: str, xcolumn: int, ycolumn: int, world: bool, xhours: bool,
            yhours: bool):
    """rg_rdxy."""
    xs, ys = [], []
    maxcols = max(xcolumn, ycolumn)
    for line in text.splitlines():
        words = line.split()
        xval = yval = None
        for i in range(1, maxcols + 1):
            if i > len(words):
                break
            if i == xcolumn:
                xval = iraffmt.ctod(words[i - 1])
            elif i == ycolumn:
                yval = iraffmt.ctod(words[i - 1])
        if xval is None or yval is None or xval >= 1.6e308 or yval >= 1.6e308:
            continue
        xs.append(xval)
        ys.append(yval)
    if world:
        if xhours:
            xs = [x * 15.0 for x in xs]
        if yhours:
            ys = [y * 15.0 for y in ys]
    return xs, ys


def _attr(mw, axis, name):
    return None if mw is None else mw.wcs.gwattrs(axis, name)


def world_format(mwr, mw, physical: bool, rlaxno: int, laxno: int, min_sigdigits: int):
    """rg_wsetfmt."""
    default = f"%{min_sigdigits + 3}.{min_sigdigits}g"
    if mwr is None or mw is None:
        return default
    if physical:
        return "%10.3f"
    fmt = _attr(mwr, rlaxno, "format")
    if fmt is None:
        fmt = _attr(mw, laxno, "format")
    if fmt is not None:
        return fmt
    axtype = _attr(mwr, rlaxno, "axtype")
    if axtype is None:
        return default
    if axtype == "ra":
        return "%11.1H"
    if axtype == "dec" or axtype[1:] in ("lon", "lat"):
        return "%11.1h"
    return default


def axstat(mw1, mw2, transpose: bool, attr: str = "axtype") -> int:
    """rg_axstat (attr axtype) and rg_projstat (wtype)."""
    x1, y1 = _attr(mw1, 1, attr) or "", _attr(mw1, 2, attr) or ""
    x2, y2 = _attr(mw2, 1, attr) or "", _attr(mw2, 2, attr) or ""
    if transpose:
        return AXSWITCHED
    if x1 == x2 and y1 == y2:
        return AXEQUAL
    if x1 == y2 and y1 == x2:
        return AXSWITCHED
    return AXNOTEQUAL


def coords_table(xref, yref, xin, yin, wxref, wyref, xformat, yformat, wxformat,
                 wyformat) -> str:
    """rg_wcoords."""
    out = ["# \tColumn 1: reference logical x coordinate\n",
           "# \tColumn 2: reference logical y coordinate\n",
           "# \tColumn 3: input logical x coordinate\n",
           "# \tColumn 4: input logical y coordinate\n",
           "# \tColumn 5: reference world x coordinate\n",
           "# \tColumn 6: reference world y coordinate\n", "\n"]
    fmt = f"{xformat}  {yformat}    {xformat}  {yformat}    {wxformat}  {wyformat}\n"
    for row in zip(xref, yref, xin, yin, wxref, wyref, strict=True):
        out.append(fprintf(fmt, *row))
    return "".join(out)
