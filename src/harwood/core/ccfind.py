"""IRAF's ccfind (images.imcoords): the stars of a catalogue of ra / dec found
in an image, ported from t_ccfind.x.

Each position is carried from the input sky system to the image's -- its WCS
(usewcs) or one built from a reference point, scales and rotations as
ccsetwcs builds it -- and, with center, refined by cc_center: the marginal
centroid apphot's centroid algorithm also uses, in a search box first and
then in a smaller centring box, until it moves by no more than tolerance
pixels. Off-image and uncenterable objects are skipped with IRAF's message;
the rest are written with their x and y appended.
"""

from __future__ import annotations

import numpy as np

from . import liststr
from . import skyctran as ST
from . import skywcs as SK
from .ccmap import _nint

f32 = np.float32


class CenterError(ValueError):
    pass


def _threshold(raster: np.ndarray, datamin, datamax, back):
    """cc_threshold."""
    lo = hi = None
    if datamin is None or datamax is None:
        lo, hi = f32(raster.min()), f32(raster.max())
    if datamin is not None:
        lo = f32(datamin)
    if datamax is not None:
        hi = f32(datamax)
    if back is None:
        v = raster.astype(np.float64).ravel()
        if hi != lo:
            v = v[(v >= lo) & (v <= hi)]
        if v.size == 0:
            raise CenterError("No data in good data range")
        s = 0.0
        for value in v:                  # awvgr: summed in double, in order
            s += float(value)
        sky = f32(s / v.size) if v.size > 1 else f32(s)
    else:
        sky = f32(back)
    return f32(max(lo, sky)), hi, sky


def _marginal(raster: np.ndarray, axis: int, lo, hi, back) -> np.ndarray:
    """cc_rowsum (axis 0: summed over the rows) and cc_colsum (axis 1)."""
    ny, nx = raster.shape
    if axis == 0:
        acc = np.zeros(nx, dtype=f32)
        for j in range(ny):
            pix = raster[j, :]
            ok = (lo <= pix) & (pix <= hi)
            acc = np.where(ok, ((acc + pix).astype(f32) - back).astype(f32), acc)
        acc = (acc / f32(ny)).astype(f32)
        if acc.min() < 0.0:
            raise CenterError("Negative value in marginal row")
    else:
        acc = np.zeros(ny, dtype=f32)
        for i in range(nx):
            pix = raster[:, i]
            ok = (lo <= pix) & (pix <= hi)
            acc = np.where(ok, ((acc + pix).astype(f32) - back).astype(f32), acc)
        acc = (acc / f32(nx)).astype(f32)
        if acc.min() < 0.0:
            raise CenterError("Negative value in marginal column")
    return acc


def _ctr1d(a: np.ndarray) -> float:
    """cc_ctr1d."""
    sumi = sumix = f32(0.0)
    for i, pix in enumerate(a):
        sumi = f32(sumi + pix)
        sumix = f32(sumix + f32(pix * f32(i)))
    if sumi == 0.0:
        raise CenterError("The center is undefined")
    return float(f32(sumix / sumi))


def center(data: np.ndarray, sbox: int, cbox: int, datamin, datamax, back, maxiter: int,
           tolerance: int, xinit: float, yinit: float):
    """cc_center: (x, y), or None when it cannot center (ERR)."""
    ny_len, nx_len = data.shape
    xold, yold = xinit, yinit
    xnew = ynew = 0.0
    for i in range(1, maxiter + 1):
        fbox = sbox if i == 1 else cbox
        x1 = max(_nint(xold) - fbox, 1)
        x2 = min(_nint(xold) + fbox, nx_len)
        y1 = max(_nint(yold) - fbox, 1)
        y2 = min(_nint(yold) + fbox, ny_len)
        try:
            buf = data[y1 - 1:y2, x1 - 1:x2]
            if buf.size == 0:
                raise CenterError("empty")
            lo, hi, sky = _threshold(buf, datamin, datamax, back)
            xnew = x1 + _ctr1d(_marginal(buf, 0, lo, hi, sky))
            ynew = y1 + _ctr1d(_marginal(buf, 1, lo, hi, sky))
        except CenterError:
            return None
        if i > 1 and (abs(_nint(xnew) - _nint(xold)) <= tolerance
                      and abs(_nint(ynew) - _nint(yold)) <= tolerance):
            return xnew, ynew
        xold, yold = xnew, ynew
    return None


def listran(text: str, name: str, hdrfile: str, data, cin: ST.Sky, cout: ST.Sky,
            lngcolumn: int, latcolumn: int, ilngunits: int, ilatunits: int,
            olngunits: int, olatunits: int, centre: bool, sbox: int, cbox: int, datamin,
            datamax, back, maxiter: int, tol: int, xformat: str, yformat: str,
            min_sigdigits: int, warn):
    """cc_listran: the lines written and the number located."""
    ctin = ST.ictran(cin)
    ctout = ST.octran(cout)
    til = ilngunits if ilngunits > 0 else cin.coo.nlngunits
    tib = ilatunits if ilatunits > 0 else cin.coo.nlatunits
    tol_ = olngunits if olngunits > 0 else cout.coo.nlngunits
    tob = olatunits if olatunits > 0 else cout.coo.nlatunits
    xf, yf = ST.oformats(cin, cout, xformat, yformat, tol_, tob)
    til, tib = ST.iunits(cin, til, tib)
    tol_, tob = ST.ounits(cout, tol_, tob)
    ny_len, nx_len = data.shape
    out = []
    ncenter = 0
    for nline, raw in enumerate(text.splitlines(keepends=True), start=1):
        if not raw.endswith("\n"):
            raw += "\n"
        stripped = raw.lstrip(" \t")
        if stripped.startswith("#") or stripped.strip("\n") == "":
            out.append(raw)
            continue
        line = liststr.detab(raw)
        pos = liststr.find_fields(line)
        nfields = len(pos) - 1
        if lngcolumn > nfields or latcolumn > nfields:
            warn(f"Skipping object {nline} in file {name}: too few fields")
            continue
        ilng, nsl = liststr.get_num(liststr.field(line, pos, lngcolumn), True)
        if ilng is None:
            warn(f"Skipping object {nline} in file {name}: bad ra value")
            continue
        ilat, nsb = liststr.get_num(liststr.field(line, pos, latcolumn), True)
        if ilat is None:
            warn(f"Skipping object {nline} in file {name}: bad dec value")
            continue
        olng, olat = ST.incc(cin, ctin, til, tib, float(ilng), float(ilat))
        tlng, tlat = SK.lltran(cin.coo, cout.coo, olng, olat, None, None, 0.0, 0.0)
        olng, olat = ST.outcc(cout, ctout, tol_, tob, tlng, tlat, tlng, tlat)
        if (olng < 0.5 or olng > nx_len + 0.5 or olat < 0.5 or olat > ny_len + 0.5):
            warn(f"Skipping object {nline} in file {name}: off image {hdrfile}")
            continue
        if centre:
            found = center(data, sbox, cbox, datamin, datamax, back, maxiter, tol,
                           olng, olat)
            if found is None:
                warn(f"Skipping object {nline} in file {name}: cannot center in image "
                     f"{hdrfile}")
                continue
            olng, olat = found
        out.append(liststr.append_line(line, [(olng, xf, nsl), (olat, yf, nsb)],
                                       min_sigdigits))
        ncenter += 1
    return "".join(out), ncenter
