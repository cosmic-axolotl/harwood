"""imcoords' ccmap without the task: the plate solution of an image fitted to a
list of matched pixel and celestial positions -- pkg/images/imcoords/src/
t_ccmap.x and ccfunc.x (cc_nwcsim, cc_wcscor, cc_rdproj) and
pkg/images/lib/rgccwcs.x (rg_celtostd, rg_stdtocel), with images/lib/geofit
(core.geomap) for the fit itself, in double.

What follows from IRAF's code, kept:

* the celestial positions are projected about the reference point into
  standard coordinates, in arcseconds, and the fit is geomap's from pixels to
  those; the reference point is the mean of the positions on the sphere unless
  one is given;
* xmin, xmax, ymin and ymax only set the surfaces' limits: no point is dropped
  by them;
* a reference pixel given with refpoint = user holds the linear surfaces of a
  general fit to standard coordinate 0 there (gsurfit's GSXREF, GSYREF and
  GSZREF), and the record's xrefmean and yrefmean become 0;
* a results file shared by fits done apart is lost: IRAF never closes it;
* the wcs rms is the linear part's alone, except for tnx and zpx, which carry
  the distortion; with tnx and no distortion fitted the image gets a tan;
* the residual of a longitude in hours is scaled by the cosine of the
  latitude; in degrees and radians it is not.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import geomap as G
from . import gsurfit, imwcs, iraffmt, liststr, mwctran
from . import skywcs as SK
from .apphot_text import fprintf
from .imcctran import ctypeim, saveim_sky
from .mwctran import DRADIAN, degtorad, radtodeg
from .wcsedit import mw_open, newsystem

PROJLIST = ["lin", "azp", "tan", "sin", "stg", "arc", "zpn", "zea", "air", "cyp", "car",
            "mer", "cea", "cop", "cod", "coe", "coo", "bon", "pco", "gls", "par", "ait",
            "mol", "csc", "qsc", "tsc", "tnx", "zpx"]
REFPOINTS = ["coords", "user", "tweak"]
CC_COORDS, CC_USER, CC_TWEAK = 1, 2, 3
PIXTYPE_PHYSICAL = 3
DPI = mwctran.DPI
DTWOPI = mwctran.DTWOPI


class CcmapError(ValueError):
    pass


def ddegtorad(x: float) -> float:
    return x / DRADIAN


def dradtodeg(x: float) -> float:
    return x * DRADIAN


def _nint(x: float) -> int:
    return int(math.floor(x + 0.5)) if x >= 0 else -int(math.floor(-x + 0.5))


def _gd(v) -> str:
    """%g of a double, as dtput and sprintf print it."""
    return "INDEF" if v is None else iraffmt.g(float(v), double=True)


# ------------------------------------------------------------- projection


def _words(text: str) -> list[str]:
    """gargwrd's words: blank separated, a quoted string one word."""
    out, i = [], 0
    while i < len(text):
        while i < len(text) and text[i] in " \t\n":
            i += 1
        if i >= len(text):
            break
        if text[i] == '"':
            j = text.find('"', i + 1)
            j = len(text) if j < 0 else j
            out.append(text[i + 1:j])
            i = j + 1
        else:
            j = i
            while j < len(text) and text[j] not in " \t\n":
                j += 1
            out.append(text[i:j])
            i = j
    return out


def rdproj(text: str) -> tuple[int, str]:
    """cc_rdproj: a projection file -- its first word the projection, then a
    keyword and a value on each line -- as (projection, projection string)."""
    lines = text.splitlines()
    if not lines:
        return 0, ""
    words = _words(lines[0])
    if not words:
        return 0, ""
    proj = SK.strdic(words[0], PROJLIST)
    if proj <= 0 or proj == 1:
        return 0, ""
    out = PROJLIST[proj - 1]
    for line in lines[1:]:
        w = _words(line)
        if len(w) < 2:
            continue
        out += f" {w[0]} = {w[1]}"
    return proj, out


def projection(value: str) -> tuple[int, str]:
    """t_ccmap's projection: a file of that name if there is one, else a name
    of the list; "" (linear) for lin or a name not in it."""
    path = Path(value)
    if value and path.is_file():
        return rdproj(path.read_text(encoding="utf-8", errors="replace"))
    words = _words(value)
    proj = SK.strdic(words[0], PROJLIST) if words else 0
    if proj <= 0 or proj == 1:
        return proj, ""
    return proj, value


def _projpars(projstr: str):
    """sscan of a projection string: its keyword = value pairs."""
    w = _words(projstr)[1:]
    pairs = []
    i = 0
    while i < len(w):
        key = w[i]
        if i + 1 >= len(w) or w[i + 1] != "=":
            break
        if i + 2 >= len(w):
            break
        pairs.append((key, w[i + 2]))
        i += 3
    return pairs


def _todeg(v: float, units: int) -> float:
    if units == SK.RADIANS:
        return radtodeg(v)
    if units == SK.HOURS:
        return 15.0 * v
    return v


def _fromdeg(v: float, units: int) -> float:
    if units == SK.RADIANS:
        return degtorad(v)
    if units == SK.HOURS:
        return v / 15.0
    return v


def projwcs(projstr: str, reflng: float, reflat: float, lngunits: int,
            latunits: int) -> imwcs.Mwcs:
    """rg_projwcs: a 2-D MWCS with the projection about the reference point,
    unit CD and R at 0."""
    mw = mw_open(2)
    wp = mw.wcs
    if not projstr:
        wp.swtype([1, 2], "linear", "")
    else:
        words = projstr.split(None, 1)
        pars = words[1] if len(words) > 1 else ""
        wp.swtype([1, 2], words[0], f"axis 1: axtype = ra {pars} axis 2: axtype = dec {pars}")
    wp.r = np.zeros(2)
    wp.w = np.array([_todeg(reflng, lngunits), _todeg(reflat, latunits)])
    wp.cd = np.eye(2)
    return mw


def celtostd(projstr, lngs, lats, reflng, reflat, lngunits, latunits):
    """rg_celtostd: standard coordinates, in degrees."""
    mw = projwcs(projstr, reflng, reflat, lngunits, latunits)
    ct = mwctran.sctran(mw, "world", "logical", [1, 2])
    xi, eta = [], []
    for lng, lat in zip(lngs, lats, strict=True):
        a, b = ct.c2(_todeg(lng, lngunits), _todeg(lat, latunits))
        xi.append(a)
        eta.append(b)
    return xi, eta


def stdtocel(projstr, xi, eta, reflng, reflat, lngunits, latunits):
    """rg_stdtocel."""
    mw = projwcs(projstr, reflng, reflat, lngunits, latunits)
    ct = mwctran.sctran(mw, "logical", "world", [1, 2])
    lngs, lats = [], []
    for a, b in zip(xi, eta, strict=True):
        lng, lat = ct.c2(a, b)
        lngs.append(_fromdeg(lng, lngunits))
        lats.append(_fromdeg(lat, latunits))
    return lngs, lats


# --------------------------------------------------------- reference point


def _mean_direction(sumx, sumy, sumz):
    """The tail common to cc_refpt and the tweak: a mean vector back to a
    longitude and latitude, in radians."""
    tpa = math.atan2(sumy, sumx)
    if tpa < 0.0:
        tpa = tpa + DTWOPI
    if tpa >= DTWOPI:
        tpa = tpa - DTWOPI
    tr = sumz
    if abs(tr) > 0.99:
        if tr < 0.0:
            tr = DPI - math.asin(math.sqrt(sumx * sumx + sumy * sumy))
        else:
            tr = math.asin(math.sqrt(sumx * sumx + sumy * sumy))
    else:
        tr = math.acos(tr)
    sumx = math.sin(tr) * math.cos(tpa)
    sumy = math.sin(tr) * math.sin(tpa)
    sumz = math.cos(tr)
    lng = math.atan2(sumy, sumz)
    if lng < 0.0:
        lng = lng + DTWOPI
    if lng >= DTWOPI:
        lng = lng - DTWOPI
    lat = sumx
    if abs(lat) > 0.99:
        if lat < 0.0:
            lat = -math.acos(math.sqrt(sumy ** 2 + sumz ** 2))
        else:
            lat = math.acos(math.sqrt(sumy ** 2 + sumz ** 2))
    else:
        lat = math.asin(lat)
    return lng, lat


def _torad(v: float, units: int) -> float:
    if units == SK.HOURS:
        return ddegtorad(15.0 * v)
    if units == SK.DEGREES:
        return ddegtorad(v)
    return v


def _fromrad(v: float, units: int) -> float:
    if units == SK.HOURS:
        return dradtodeg(v) / 15.0
    if units == SK.DEGREES:
        return dradtodeg(v)
    return v


def refpt(coo: SK.Coo, lngs, lats) -> tuple[float, float]:
    """cc_refpt: the mean position on the sphere."""
    sumx = sumy = sumz = 0.0
    for lng, lat in zip(lngs, lats, strict=True):
        tlng = _torad(lng, coo.nlngunits)
        tlat = _torad(lat, coo.nlatunits)
        sumx = sumx + math.sin(tlat)
        sumy = sumy + math.cos(tlat) * math.sin(tlng)
        sumz = sumz + math.cos(tlat) * math.cos(tlng)
    n = len(lngs)
    lng, lat = _mean_direction(sumx / n, sumy / n, sumz / n)
    return _fromrad(lng, coo.nlngunits), _fromrad(lat, coo.nlatunits)


# --------------------------------------------------------------- reading


@dataclass
class Points:
    xref: list = field(default_factory=list)
    yref: list = field(default_factory=list)
    lngref: list = field(default_factory=list)
    latref: list = field(default_factory=list)


def read_list(text: str, cols: tuple[int, int, int, int]) -> Points:
    """cc_rdxyrd1's reading: the four columns of each line that has them all
    as numbers; comments and blank lines skipped."""
    pts = Points()
    for raw in text.splitlines():
        s = raw.lstrip(" \t")
        if not s or s.startswith("#"):
            continue
        line = liststr.detab(raw)
        pos = liststr.find_fields(line)
        nfields = len(pos) - 1
        vals = []
        for c in cols:
            if c > nfields:
                break
            v, _ = liststr.get_num(liststr.field(line, pos, c), True)
            if v is None:
                break
            vals.append(v)
        if len(vals) < 4:
            continue
        pts.xref.append(vals[0])
        pts.yref.append(vals[1])
        pts.lngref.append(vals[2])
        pts.latref.append(vals[3])
    return pts


def tweak(pts: Points, icoo: SK.Coo, sky, xtan: float, ytan: float, ratan: float,
          dectan: float):
    """cc_rdxyrd1's tweak: the image WCS moved to the given tangent point, the
    mean offset of the listed positions from where it puts them, and the
    tangent point shifted by it. (shift in arcsec, ratan, dectan)."""
    coo = dataclasses.replace(sky.coo)
    coo.nlngunits = SK.DEGREES
    mw = sky.mw
    (lng1,), (lat1,) = SK.ultran(icoo, coo, [ratan], [dectan])
    wp = mw.wcs
    r = np.zeros(mw.ndim) if wp.r is None else np.array(wp.r, dtype=float)
    w = np.zeros(mw.ndim) if wp.w is None else np.array(wp.w, dtype=float)
    r[0], r[1] = xtan, ytan
    w[0], w[1] = lng1, lat1
    wp.r, wp.w = r, w
    ct = mwctran.sctran(mw, "logical", "world", [1, 2])
    sumx = sumy = sumz = 0.0
    for x, y, lng, lat in zip(pts.xref, pts.yref, pts.lngref, pts.latref, strict=True):
        lng1, lat1 = ct.c2(x, y)
        (lng2,), (lat2,) = SK.ultran(icoo, coo, [lng], [lat])
        lng1, lat1 = ddegtorad(lng1), ddegtorad(lat1)
        lng2, lat2 = ddegtorad(lng2), ddegtorad(lat2)
        sumx = sumx + (math.sin(lat2) - math.sin(lat1))
        sumy = sumy + (math.cos(lat2) * math.sin(lng2) - math.cos(lat1) * math.sin(lng1))
        sumz = sumz + (math.cos(lat2) * math.cos(lng2) - math.cos(lat1) * math.cos(lng1))
    n = len(pts.xref)
    sumx, sumy, sumz = sumx / n, sumy / n, sumz / n
    r = math.sqrt(sumx ** 2 + sumy ** 2 + sumz ** 2) / 2
    r = 2 * math.atan2(r, math.sqrt(max(0.0, 1.0 - r)))
    shift = 3600 * dradtodeg(r)
    (lng1,), (lat1,) = SK.ultran(icoo, coo, [ratan], [dectan])
    lng2, lat2 = ddegtorad(lng1), ddegtorad(lat1)
    x = math.sin(lat2) + sumx
    y = math.cos(lat2) * math.sin(lng2) + sumy
    z = math.cos(lat2) * math.cos(lng2) + sumz
    lng2, lat2 = _mean_direction(x, y, z)
    (ra,), (dec,) = SK.ultran(coo, icoo, [dradtodeg(lng2)], [dradtodeg(lat2)])
    return shift, ra, dec


# ------------------------------------------------------------------- fit


def evaluate(sx1, sy1, sx2, sy2, xref, yref):
    """cc_eval."""
    x = np.asarray(xref, dtype=float)
    y = np.asarray(yref, dtype=float)
    xi = gsurfit.vector(sx1, x, y)
    if sx2 is not None:
        xi = gsurfit.vector(sx2, x, y) + xi
    eta = gsurfit.vector(sy1, x, y)
    if sy2 is not None:
        eta = gsurfit.vector(sy2, x, y) + eta
    return [float(v) for v in xi], [float(v) for v in eta]


def _twts(fit: G.Fit, w) -> list:
    twts = [float(v) for v in w]
    for i in fit.rejected:
        if w[i] > 0.0:
            twts[i] = 0.0
    return twts


def rms(fit: G.Fit, xi, eta, xifit, etafit, w):
    """cc_rms."""
    twts = _twts(fit, w)
    xr = er = 0.0
    for i in range(len(xi)):
        xr = xr + twts[i] * (xi[i] - xifit[i]) ** 2
        er = er + twts[i] * (eta[i] - etafit[i]) ** 2
    ngood = max(0, fit.npts - fit.nwts0)
    if ngood > 1:
        return math.sqrt(xr / (ngood - 1)), math.sqrt(er / (ngood - 1))
    return 0.0, 0.0


def _geometry(fit: G.Fit, sx1, sy1):
    """geo_gcoeffd, the reference pixel, the scales and rotations in double."""
    xshift, yshift, a, b, c, d = (float(v) for v in G._gcoeff(fit, sx1, sy1))
    denom = a * d - c * b
    xpix = None if denom == 0.0 else (b * yshift - d * xshift) / denom
    ypix = None if denom == 0.0 else (c * xshift - a * yshift) / denom
    xscale = math.sqrt(a * a + c * c)
    yscale = math.sqrt(b * b + d * d)
    xrot = 0.0 if G.fp_equald(a, 0.0) and G.fp_equald(c, 0.0) else radtodeg(math.atan2(-c, a))
    if xrot < 0.0:
        xrot = xrot + 360.0
    yrot = 0.0 if G.fp_equald(b, 0.0) and G.fp_equald(d, 0.0) else radtodeg(math.atan2(b, d))
    if yrot < 0.0:
        yrot = yrot + 360.0
    return dict(xshift=xshift, yshift=yshift, a=a, b=b, c=c, d=d, xpix=xpix, ypix=ypix,
                xscale=xscale, yscale=yscale, xrot=xrot, yrot=yrot)


_UNITFMT = {SK.DEGREES: "%0.2h", SK.RADIANS: "%0.7g", SK.HOURS: "%0.3h"}
_UNITNAME = {SK.DEGREES: "degrees", SK.RADIANS: "radians", SK.HOURS: "hours"}


def show(fit: G.Fit, coo: SK.Coo, projstr: str, lngref, latref, comment: bool) -> str:
    """cc_show."""
    g = _geometry(fit, fit.sx1, fit.sy1)
    i = "#     " if comment else "    "
    out = "# Coordinate mapping parameters\n" if comment else "Coordinate mapping parameters\n"
    if not projstr:
        out += f"{i}Sky projection geometry: lin\n"
    else:
        out += f"{i}Sky projection geometry: {_words(projstr)[0]}\n"
        for key, value in _projpars(projstr):
            out += f"{i}Projection parameter {key}: {value}\n"
    fmt = (f"{i}Reference point: {_UNITFMT.get(coo.nlngunits, '')}  "
           f"{_UNITFMT.get(coo.nlatunits, '')}  ({_UNITNAME.get(coo.nlngunits, '')}  "
           f"{_UNITNAME.get(coo.nlatunits, '')})\n")
    out += fprintf(fmt, lngref, latref)
    out += fprintf(f"{i}Reference point: %0.3f  %0.3f  (pixels  pixels)\n", g["xpix"],
                   g["ypix"])
    out += fprintf(f"{i}X and Y scale: %0.3f  %0.3f  (arcsec/pixel  arcsec/pixel)\n",
                   g["xscale"], g["yscale"])
    out += fprintf(f"{i}X and Y axis rotation: %0.3f  %0.3f  (degrees  degrees)\n",
                   g["xrot"], g["yrot"])
    return out


def record(fit: G.Fit, coo: SK.Coo, projection_index: int, projstr: str, xrefpt, yrefpt,
           wcsrms) -> str:
    """cc_out: the database record."""
    npts = max(0, fit.npts - fit.nwts0)
    xrms = max(0.0, float(fit.xrms))
    yrms = max(0.0, float(fit.yrms))
    if npts > 1:
        xrms = math.sqrt(xrms / (npts - 1))
        yrms = math.sqrt(yrms / (npts - 1))
    else:
        xrms = yrms = 0.0
    g = _geometry(fit, fit.sx1, fit.sy1)
    pix = SK.wrdstr(coo.pixtype, SK.PIXTYPE_LIST) or "logical"
    proj = (PROJLIST[projection_index - 1] if 1 <= projection_index <= len(PROJLIST)
            else "tan")
    out = [f"# {iraffmt.cnvtime()}\n", f"begin\t{fit.record}\n",
           f"\txrefmean\t{_gd(fit.xoref)}\n", f"\tyrefmean\t{_gd(fit.yoref)}\n",
           f"\tlngmean\t\t{_gd(fit.xoin)}\n", f"\tlatmean\t\t{_gd(fit.yoin)}\n",
           f"\tpixsystem\t{pix}\n", f"\tcoosystem\t{coo.coosystem}\n",
           f"\tprojection\t{proj}\n"]
    for key, value in _projpars(projstr):
        out.append(f"\t{key}\t\t{value}\n")
    out += [f"\tlngref\t\t{_gd(xrefpt)}\n", f"\tlatref\t\t{_gd(yrefpt)}\n",
            f"\tlngunits\t{_UNITNAME.get(coo.nlngunits, '')}\n",
            f"\tlatunits\t{_UNITNAME.get(coo.nlatunits, '')}\n",
            f"\txpixref\t\t{_gd(g['xpix'])}\n", f"\typixref\t\t{_gd(g['ypix'])}\n",
            f"\tgeometry\t{G.GEOMETRIES[fit.geometry - 1]}\n",
            f"\tfunction\t{fit.function}\n",
            f"\txishift\t\t{_gd(g['xshift'])}\n", f"\tetashift\t{_gd(g['yshift'])}\n",
            f"\txmag\t\t{_gd(g['xscale'])}\n", f"\tymag\t\t{_gd(g['yscale'])}\n",
            f"\txrotation\t{_gd(g['xrot'])}\n", f"\tyrotation\t{_gd(g['yrot'])}\n",
            f"\twcsxirms\t{_gd(wcsrms[0])}\n", f"\twcsetarms\t{_gd(wcsrms[1])}\n",
            f"\txirms\t\t{_gd(xrms)}\n", f"\tetarms\t\t{_gd(yrms)}\n"]
    for name, sx, sy in (("surface1", fit.sx1, fit.sy1), ("surface2", fit.sx2, fit.sy2)):
        xs = gsurfit.save(sx) if sx is not None else []
        ys = gsurfit.save(sy) if sy is not None else []
        n = max(len(xs), len(ys))
        xs += [0.0] * (n - len(xs))
        ys += [0.0] * (n - len(ys))
        out.append(f"\t{name}\t{n}\n")
        out += [f"\t\t\t{_gd(a)}\t{_gd(b)}\n" for a, b in zip(xs, ys, strict=True)]
    return "".join(out)


def listing(fit: G.Fit, coo: SK.Coo, pts: Points, lngfit, latfit, w) -> str:
    """cc_plist."""
    lu = _UNITNAME.get(coo.nlngunits, "radians")
    tu = _UNITNAME.get(coo.nlatunits, "radians")
    twts = _twts(fit, w)
    out = ["\n# Input Coordinate Listing\n", "#     Column 1: X (pixels)\n",
           "#     Column 2: Y (pixels)\n", f"#     Column 3: Ra / Longitude ({lu})\n",
           f"#     Column 4: Dec / Latitude ({tu})\n",
           f"#     Column 5: Fitted Ra / Longitude ({lu})\n",
           f"#     Column 6: Fitted Dec / Latitude ({tu})\n",
           "#     Column 7: Residual Ra / Longitude (arcseconds)\n",
           "#     Column 8: Residual Dec / Latitude (arcseconds)\n\n"]

    def f12(units):
        return {SK.HOURS: "%12.3h", SK.DEGREES: "%12.2h"}.get(units, "%12.7g")

    fmt = (f"%10.3f %10.3f  {f12(coo.nlngunits)} {f12(coo.nlatunits)}  "
           f"{f12(coo.nlngunits)} {f12(coo.nlatunits)}  %6.3f %6.3f\n")
    for i in range(len(pts.xref)):
        lng, lat = pts.lngref[i], pts.latref[i]
        if coo.nlngunits == SK.DEGREES:
            diflng = (lng - lngfit[i]) * 3600.0
        elif coo.nlngunits == SK.HOURS:
            diflng = 15.0 * (lng - lngfit[i]) * 3600.0 * math.cos(degtorad(lat))
        elif coo.nlngunits == SK.RADIANS:
            diflng = radtodeg(lng - lngfit[i]) * 3600.0
        else:
            diflng = lng - lngfit[i]
        if coo.nlatunits == SK.DEGREES:
            diflat = (lat - latfit[i]) * 3600.0
        elif coo.nlatunits == SK.HOURS:
            diflat = 15.0 * (lat - latfit[i]) * 3600.0
        elif coo.nlatunits == SK.RADIANS:
            diflat = radtodeg(lat - latfit[i]) * 3600.0
        else:
            diflat = lat - latfit[i]
        if twts[i] > 0.0:
            cols = (lngfit[i], latfit[i], diflng, diflat)
        else:
            cols = (None, None, None, None)
        out.append(fprintf(fmt, pts.xref[i], pts.yref[i], lng, lat, *cols))
    out.append("\n")
    return "".join(out)


# -------------------------------------------------------------- image wcs


def _gsencode(sf) -> str:
    """cc_gsencode: each coefficient with "%g ", blank after the last too."""
    return "".join(f"{_gd(v)} " for v in gsurfit.save(sf))


def wcscor(nx_len: int, ny_len: int, wp: imwcs.System, sx1, sx2, sy1, sy2, xiaxis: int,
           etaaxis: int) -> None:
    """cc_wcscor: the distortion refitted as a function of the linear standard
    coordinates, in degrees, on a grid over the fit's range, and kept as the
    lngcor and latcor attributes."""
    if sx2 is None and sy2 is None:
        return
    if sx1.type != sy1.type:
        return
    function = min(sx1.type, sy1.type)
    sxmin = max(float(sx1.xmin), float(sy1.xmin))
    sxmax = min(float(sx1.xmax), float(sy1.xmax))
    symin = max(float(sx1.ymin), float(sy1.ymin))
    symax = min(float(sx1.ymax), float(sy1.ymax))
    xs = sx2 if sx2 is not None else sx1
    ys = sy2 if sy2 is not None else sy1
    xxorder, xyorder, xxterms = xs.xorder, xs.yorder, xs.xterms
    yxorder, yyorder, yxterms = ys.xorder, ys.yorder, ys.xterms
    ratio = float(ny_len) / float(nx_len)
    nx = max(xxorder + 3, yxorder + 3, 10)
    ny = max(yyorder + 3, xyorder + 3, _nint(ratio * 10))
    xstep = (sxmax - sxmin) / (nx - 1)
    ystep = (symax - symin) / (ny - 1)
    xpix, ypix = [], []
    y = symin
    for _j in range(ny):
        x = sxmin
        for _i in range(nx):
            xpix.append(x)
            ypix.append(y)
            x = x + xstep
        y = y + ystep
    xp, yp = np.array(xpix), np.array(ypix)
    xilin = gsurfit.vector(sx1, xp, yp) / 3600.0
    etalin = gsurfit.vector(sy1, xp, yp) / 3600.0
    ximin, ximax = float(xilin.min()), float(xilin.max())
    etamin, etamax = float(etalin.min()), float(etalin.max())
    wgt = np.ones(len(xpix))
    if sx2 is not None:
        dxi = gsurfit.vector(sx2, xp, yp) / 3600.0
        nsx2 = gsurfit.init(function, xxorder, xyorder, xxterms, ximin, ximax, etamin,
                            etamax)
        gsurfit.fit(nsx2, xilin, etalin, dxi, wgt)
        wp.swattrs(xiaxis, "lngcor", _gsencode(nsx2))
    if sy2 is not None:
        deta = gsurfit.vector(sy2, xp, yp) / 3600.0
        nsy2 = gsurfit.init(function, yxorder, yyorder, yxterms, ximin, ximax, etamin,
                            etamax)
        gsurfit.fit(nsy2, xilin, etalin, deta, wgt)
        wp.swattrs(etaaxis, "latcor", _gsencode(nsy2))


def _newmw(header, projstr: str, drop_tnx: bool):
    """The start of cc_nwcsim and cc_userwcs: the image's MWCS, a new one with
    its lterm and axis map and the system "image" (or the image's own, when it
    has one by that name), the projection on axes 1 and 2."""
    mw = imwcs.loadim(header)
    ndim = mw.ndim
    mwnew = mw_open(ndim)
    has_image = any(s.name == "image" for s in mw.systems)
    newsystem(mwnew, mw.wcs.name if has_image else "image", ndim)
    mwnew.ltm, mwnew.ltv = mw.ltm.copy(), mw.ltv.copy()
    mwnew.axmap = mw.axmap
    wp = mwnew.wcs
    name = ""
    if not projstr:
        wp.swtype([1, 2], "linear", "")
    else:
        words = projstr.split(None, 1)
        name = words[0]
        pars = words[1] if len(words) > 1 else ""
        if name == "tnx" and drop_tnx:
            name = "tan"
        wp.swtype([1, 2], name, f"axis 1: axtype = ra {pars} axis 2: axtype = dec {pars}")
    return mwnew, name


def _install(header, mwnew, coo: SK.Coo, name: str, nr, w, ncd, transpose: bool,
             cor=None) -> None:
    """The end of cc_nwcsim and cc_userwcs: the wterm in the image's pixels,
    the distortion, the sky keywords, the WCS saved, the CTYPEs."""
    wp = mwnew.wcs
    if coo.pixtype == PIXTYPE_PHYSICAL:
        wp.r, wp.w, wp.cd = nr, w, ncd
    else:
        cd = imwcs._mmul(ncd, mwnew.ltm)
        iltm = imwcs.invertd(mwnew.ltm)
        r = imwcs._vmul(iltm, nr - mwnew.ltv)
        wp.r, wp.w, wp.cd = r, w, cd
    if cor is not None:
        cor(wp)
    tcoo = dataclasses.replace(coo)
    tcoo.plngax, tcoo.platax = (1, 2) if not transpose else (2, 1)
    saveim_sky(tcoo, mwnew, header)
    imwcs.saveim(mwnew, header)
    wtype = SK.strdic(name, PROJLIST) if name else 0
    tcoo.wtype = wtype if wtype > 0 else coo.wtype
    ctypeim(tcoo, header)


def nwcsim(header, sx1, sy1, sx2, sy2, coo: SK.Coo, projstr: str, lngref: float,
           latref: float, transpose: bool = False) -> None:
    """cc_nwcsim: the image's WCS replaced by the fitted one."""
    mwnew, name = _newmw(header, projstr, sx2 is None and sy2 is None)
    ndim = mwnew.ndim
    ax1, ax2 = 1, 2
    tlng = _todeg(lngref, coo.nlngunits)
    tlat = _todeg(latref, coo.nlatunits)
    w = np.zeros(ndim)
    if not transpose:
        w[ax1 - 1], w[ax2 - 1] = tlng, tlat
    else:
        w[ax1 - 1], w[ax2 - 1] = tlat, tlng
    g = _geometry(G.Fit(real=False), sx1, sy1)
    nr = np.zeros(ndim)
    nr[ax1 - 1] = np.nan if g["xpix"] is None else g["xpix"]
    nr[ax2 - 1] = np.nan if g["ypix"] is None else g["ypix"]
    a, b, c, d = g["a"], g["b"], g["c"], g["d"]
    ncd = np.zeros((ndim, ndim))

    def newcd(i, j, v):          # NEWCD(i, j): Fortran (i, j), row form [j, i]
        ncd[j - 1, i - 1] = v

    if not transpose:
        newcd(ax1, ax1, a / 3600.0)
        newcd(ax1, ax2, c / 3600.0)
        newcd(ax2, ax1, b / 3600.0)
        newcd(ax2, ax2, d / 3600.0)
    else:
        newcd(ax1, ax1, c / 3600.0)
        newcd(ax1, ax2, a / 3600.0)
        newcd(ax2, ax1, d / 3600.0)
        newcd(ax2, ax2, b / 3600.0)
    cor = None
    if name in ("zpx", "tnx") and (sx2 is not None or sy2 is not None):
        nx_len = int(header.get("NAXIS1", 1))
        ny_len = int(header.get("NAXIS2", 1))
        xa, ea = (ax1, ax2) if not transpose else (ax2, ax1)

        def cor(wp):
            wcscor(nx_len, ny_len, wp, sx1, sx2, sy1, sy2, xa, ea)
    _install(header, mwnew, coo, name, nr, w, ncd, transpose, cor)


def userwcs(header, coo: SK.Coo, projstr: str, lngref, latref, xref, yref, xscale,
            yscale, xrot, yrot, transpose: bool = False) -> None:
    """cc_userwcs: the image's WCS from a reference point, scales and
    rotations."""
    mwnew, name = _newmw(header, projstr, False)
    ndim = mwnew.ndim
    ax1, ax2 = 1, 2
    tlng = _todeg(lngref, coo.nlngunits)
    tlat = _todeg(latref, coo.nlatunits)
    w = np.zeros(ndim)
    if not transpose:
        w[ax1 - 1], w[ax2 - 1] = tlng, tlat
    else:
        w[ax2 - 1], w[ax1 - 1] = tlng, tlat
    nr = np.zeros(ndim)
    nr[ax1 - 1], nr[ax2 - 1] = xref, yref
    ncd = np.zeros((ndim, ndim))

    def newcd(i, j, v):
        ncd[j - 1, i - 1] = v

    cx, sx = math.cos(degtorad(xrot)), math.sin(degtorad(xrot))
    cy, sy = math.cos(degtorad(yrot)), math.sin(degtorad(yrot))
    if not transpose:
        newcd(ax1, ax1, xscale * cx / 3600.0)
        newcd(ax2, ax1, -yscale * sy / 3600.0)
        newcd(ax1, ax2, xscale * sx / 3600.0)
        newcd(ax2, ax2, yscale * cy / 3600.0)
    else:
        newcd(ax1, ax1, xscale * sx / 3600.0)
        newcd(ax2, ax1, yscale * cy / 3600.0)
        newcd(ax1, ax2, xscale * cx / 3600.0)
        newcd(ax2, ax2, -yscale * sy / 3600.0)
    _install(header, mwnew, coo, name, nr, w, ncd, transpose)


def usershow(coo: SK.Coo, projstr: str, lngref, latref, xref, yref, xscale, yscale,
             xrot, yrot, transpose: bool) -> str:
    """cc_usershow."""
    out = "Coordinate mapping parameters\n"
    if not projstr:
        out += "    Sky projection geometry: lin\n"
    else:
        out += f"    Sky projection geometry: {_words(projstr)[0]}\n"
        for key, value in _projpars(projstr):
            out += f"    Projection parameter {key}: {value}\n"
    fmt = (f"    Reference point: {_UNITFMT.get(coo.nlngunits, '')}  "
           f"{_UNITFMT.get(coo.nlatunits, '')}  ({_UNITNAME.get(coo.nlngunits, '')}   "
           f"{_UNITNAME.get(coo.nlatunits, '')})\n")
    out += fprintf(fmt, lngref, latref)
    label = "Ra/Dec" if coo.ctype == SK.EQUATORIAL else "Long/Lat"
    a, b = (1, 2) if not transpose else (2, 1)
    out += f"    {label} logical image axes: {a}  {b}\n"
    out += fprintf("    Reference point: %0.3f  %0.3f  (pixels  pixels)\n", xref, yref)
    out += fprintf("    X and Y scale: %0.3f  %0.3f  (arcsec/pixel  arcsec/pixel)\n",
                   xscale, yscale)
    out += fprintf("    X and Y coordinate rotation: %0.3f  %0.3f  (degrees  degrees)\n",
                   xrot, yrot)
    return out


# ------------------------------------------------- solutions (ccxytran.x)

GEO_LINEAR, GEO_DISTORTION, GEO_GEOMETRIC = 1, 2, 3


@dataclass
class Solution:
    """What cc_init_transform keeps: the sky system, the projection, the
    reference point, the surfaces and the MWCS that carries them."""

    coo: SK.Coo | None
    projstr: str = ""
    lngref: float = 0.0
    latref: float = 0.0
    sx1: object = None
    sy1: object = None
    sx2: object = None
    sy2: object = None
    mw: imwcs.Mwcs | None = None


def _mw2(projstr: str) -> imwcs.Mwcs:
    """mw_open (NULL, 2), the system "image", its projection on axes 1 and 2."""
    mw = mw_open(2)
    newsystem(mw, "image", 2)
    wp = mw.wcs
    if not projstr:
        wp.swtype([1, 2], "linear", "")
    else:
        words = projstr.split(None, 1)
        pars = words[1] if len(words) > 1 else ""
        wp.swtype([1, 2], words[0], f"axis 1: axtype = ra {pars} axis 2: axtype = dec {pars}")
    return mw


def mkwcs(coo: SK.Coo, projstr: str, lngref, latref, xref, yref, xscale, yscale, xrot,
          yrot, transpose: bool = False) -> imwcs.Mwcs:
    """cc_mkwcs: the WCS from a reference point, scales and rotations."""
    mw = _mw2(projstr)
    tlng = _todeg(lngref, coo.nlngunits)
    tlat = _todeg(latref, coo.nlatunits)
    w = np.array([tlng, tlat] if not transpose else [tlat, tlng])
    cd = np.zeros((2, 2))

    def newcd(i, j, v):
        cd[j - 1, i - 1] = v

    cx, sx = math.cos(degtorad(xrot)), math.sin(degtorad(xrot))
    cy, sy = math.cos(degtorad(yrot)), math.sin(degtorad(yrot))
    if not transpose:
        newcd(1, 1, xscale * cx / 3600.0)
        newcd(2, 1, -yscale * sy / 3600.0)
        newcd(1, 2, xscale * sx / 3600.0)
        newcd(2, 2, yscale * cy / 3600.0)
    else:
        newcd(1, 1, xscale * sx / 3600.0)
        newcd(2, 1, yscale * cy / 3600.0)
        newcd(1, 2, xscale * cx / 3600.0)
        newcd(2, 2, -yscale * sy / 3600.0)
    wp = mw.wcs
    wp.r, wp.w, wp.cd = np.array([float(xref), float(yref)]), w, cd
    return mw


def geowcs(coo: SK.Coo, projstr: str, lngref, latref, fit: G.Fit, sx1, sy1,
           transpose: bool = False) -> imwcs.Mwcs:
    """cc_geowcs: the WCS of the linear surfaces."""
    mw = _mw2(projstr)
    tlng = _todeg(lngref, coo.nlngunits)
    tlat = _todeg(latref, coo.nlatunits)
    w = np.array([tlng, tlat] if not transpose else [tlat, tlng])
    g = _geometry(fit, sx1, sy1)
    r = np.array([np.nan if g["xpix"] is None else g["xpix"],
                  np.nan if g["ypix"] is None else g["ypix"]])
    a, b, c, d = g["a"], g["b"], g["c"], g["d"]
    cd = np.zeros((2, 2))

    def newcd(i, j, v):
        cd[j - 1, i - 1] = v

    if not transpose:
        newcd(1, 1, a / 3600.0)
        newcd(1, 2, c / 3600.0)
        newcd(2, 1, b / 3600.0)
        newcd(2, 2, d / 3600.0)
    else:
        newcd(1, 1, c / 3600.0)
        newcd(1, 2, a / 3600.0)
        newcd(2, 1, d / 3600.0)
        newcd(2, 2, b / 3600.0)
    wp = mw.wcs
    wp.r, wp.w, wp.cd = r, w, cd
    return mw


def celwcs(coo: SK.Coo, projstr: str, lngref, latref) -> imwcs.Mwcs:
    """cc_celwcs: standard coordinates in degrees to the sky, unit CD."""
    mw = _mw2(projstr)
    wp = mw.wcs
    wp.r = np.zeros(2)
    wp.w = np.array([_todeg(lngref, coo.nlngunits), _todeg(latref, coo.nlatunits)])
    wp.cd = np.eye(2)
    return mw


class SolutionError(ValueError):
    pass


def _dtgstr(rec, name) -> str:
    from .geotran import GeotranError, _field

    try:
        _, v = _field(rec, name)
    except GeotranError:
        raise SolutionError(name) from None
    return v


def _dtgetd(rec, name) -> float:
    v = iraffmt.ctod(_dtgstr(rec, name))
    if v is None:
        raise SolutionError(name)
    return v


def _surface_coeffs(rec, name):
    from .geotran import _field

    i, v = _field(rec, name)
    n = int(iraffmt.ctod(v) or 0)
    xc, yc = [], []
    for words in rec[i + 1:i + 1 + n]:
        xc.append(iraffmt.ctod(words[0]) if len(words) > 0 else 0.0)
        yc.append(iraffmt.ctod(words[1]) if len(words) > 1 else 0.0)
    return n, xc, yc


def read_solution(database, record: str, geometry: int) -> Solution:
    """cc_dtrecord and cc_init_transform: the record's solution, or a Solution
    with no coo when the record cannot be read (IRAF then copies the lines)."""
    from .geotran import GeotranError, read_record
    from .skyctran import decwcs

    try:
        rec = read_record(database, record)
        sky = decwcs(_dtgstr(rec, "coosystem"))
        if sky.stat != 0 or sky.mw is not None:
            raise SolutionError("coosystem")
        coo = sky.coo
        u = SK.strdic(_dtgstr(rec, "lngunits"), ["degrees", "radians", "hours"])
        if u > 0:
            coo.nlngunits = u
        u = SK.strdic(_dtgstr(rec, "latunits"), ["degrees", "radians"])
        if u > 0:
            coo.nlatunits = u
        projection = _dtgstr(rec, "projection")
        lngref = _dtgetd(rec, "lngref")
        latref = _dtgetd(rec, "latref")
        _n, xc, yc = _surface_coeffs(rec, "surface1")
        sx1 = gsurfit.restore(xc)
        sy1 = gsurfit.restore(yc)
        sx2 = sy2 = None
        n2, xc, yc = _surface_coeffs(rec, "surface2")
        if n2 > 0 and geometry in (GEO_GEOMETRIC, GEO_DISTORTION):
            try:
                sx2 = gsurfit.restore(xc)
            except (gsurfit.GsurfitError, IndexError):
                sx2 = None
            try:
                sy2 = gsurfit.restore(yc)
            except (gsurfit.GsurfitError, IndexError):
                sy2 = None
        for i in range(10):
            try:
                v = _dtgstr(rec, f"projp{i}")
            except SolutionError:
                continue
            projection += f" projp{i} = {v}"
    except (GeotranError, SolutionError, gsurfit.GsurfitError, IndexError, OSError):
        return Solution(None)
    words = _words(projection)
    proj = SK.strdic(words[0], SK.WTYPE_LIST[:28]) if words else 0
    if proj <= 0 or proj == 1:
        projection = ""
    sol = Solution(coo, projection, lngref, latref, sx1, sy1, sx2, sy2)
    if sx2 is None and sy2 is None:
        sol.mw = geowcs(coo, projection, lngref, latref, G.Fit(real=False), sx1, sy1)
    else:
        sol.mw = celwcs(coo, projection, lngref, latref)
    return sol


def _der(sf, x, y, nx, ny) -> float:
    return float(gsurfit.derivative(sf, np.array([x]), np.array([y]), nx, ny)[0])


def do_transform(sol: Solution, ct, x: float, y: float, forward: bool):
    """cc_do_transform: through the distortion surfaces, by Newton's method
    backwards (the linear surfaces alone on the first step)."""
    sx1, sy1, sx2, sy2 = sol.sx1, sol.sy1, sol.sx2, sol.sy2
    if forward:
        xm = gsurfit.evaluate(sx1, x, y)
        if sx2 is not None:
            xm = xm + gsurfit.evaluate(sx2, x, y)
        ym = gsurfit.evaluate(sy1, x, y)
        if sy2 is not None:
            ym = ym + gsurfit.evaluate(sy2, x, y)
        return ct.c2(float(xm) / 3600.0, float(ym) / 3600.0)
    xm, ym = ct.c2(x, y)
    xm = xm * 3600.0
    ym = ym * 3600.0
    sumsx = sx1 if sx2 is None else gsurfit.add(sx1, sx2)
    sumsy = sy1 if sy2 is None else gsurfit.add(sy1, sy2)
    xt, yt = xm, ym
    newsx, newsy = sx1, sy1
    niter = 0
    while True:
        if niter == 1:
            newsx, newsy = sumsx, sumsy
        f = float(gsurfit.evaluate(newsx, xt, yt)) - xm
        fx = _der(newsx, xt, yt, 1, 0)
        fy = _der(newsx, xt, yt, 0, 1)
        g = float(gsurfit.evaluate(newsy, xt, yt)) - ym
        gx = _der(newsy, xt, yt, 1, 0)
        gy = _der(newsy, xt, yt, 0, 1)
        denom = fx * gy - fy * gx
        if denom == 0.0:
            break
        dx = (-f * gy + g * fy) / denom
        dy = (-g * fx + f * gx) / denom
        xt = xt + dx
        yt = yt + dy
        if max(abs(dx), abs(dy), abs(f), abs(g)) < 1.0e-5:
            break
        niter += 1
        if niter >= 20:
            break
    return xt, yt


def transform_text(text: str, sol: Solution, forward: bool, xcolumn: int, ycolumn: int,
                   lngunits: int, latunits: int, xformat: str, yformat: str,
                   min_sigdigits: int, name: str, warn=None) -> str:
    """cc_transform_file: each line of a coordinate file, rewritten."""
    coo = sol.coo
    tlng = lngunits if lngunits > 0 else (SK.HOURS if coo is None else coo.nlngunits)
    tlat = latunits if latunits > 0 else (SK.DEGREES if coo is None else coo.nlatunits)

    def default(units):
        if not forward:
            return "%10.3f"
        return {SK.HOURS: "%12.2h", SK.DEGREES: "%11.1h",
                SK.RADIANS: "%13.7g"}.get(units, "%10.3f")

    xfmt = xformat or default(tlng)
    yfmt = yformat or default(tlat)
    ct = None
    if sol.mw is not None:
        ct = (mwctran.sctran(sol.mw, "logical", "world", [1, 2]) if forward
              else mwctran.sctran(sol.mw, "world", "logical", [1, 2]))
    out = []
    for nline, raw in enumerate(text.splitlines(keepends=True), start=1):
        if not raw.endswith("\n"):
            raw += "\n"
        stripped = raw.lstrip(" \t")
        if stripped.startswith("#") or stripped.strip("\n") == "" or sol.mw is None:
            out.append(raw)
            continue
        line = liststr.detab(raw)
        pos = liststr.find_fields(line)
        nfields = len(pos) - 1
        if xcolumn > nfields or ycolumn > nfields:
            if warn:
                warn(f"Not enough fields in file {name} line {nline}")
            out.append(line)
            continue
        xd, nsx = liststr.get_num(liststr.field(line, pos, xcolumn), True)
        if xd is None:
            if warn:
                warn(f"Bad x value in file '{name}' at line {nline}:")
            out.append(line)
            continue
        yd, nsy = liststr.get_num(liststr.field(line, pos, ycolumn), True)
        if yd is None:
            if warn:
                warn(f"Bad y value in file '{name}' at line {nline}:")
            out.append(line)
            continue
        if not forward:
            xd = _todeg(xd, tlng)
            yd = _todeg(yd, tlat)
        if sol.sx2 is not None or sol.sy2 is not None:
            xt, yt = do_transform(sol, ct, xd, yd, forward)
        else:
            xt, yt = ct.c2(xd, yd)
        if forward:
            xt = _fromdeg(xt, tlng)
            yt = _fromdeg(yt, tlat)
        out.append(liststr.pack_line(line, pos, {xcolumn: (xt, xfmt, nsx),
                                                 ycolumn: (yt, yfmt, nsy)}, min_sigdigits))
    return "".join(out)


def read_wcs(database, record: str) -> Solution | None:
    """cc_dtwcs: the record's sky system (with its pixel system), projection,
    reference point and both surfaces; None when it cannot be read."""
    from .geotran import GeotranError, read_record
    from .skyctran import decwcs

    try:
        rec = read_record(database, record)
        sky = decwcs(_dtgstr(rec, "coosystem"))
        if sky.stat != 0 or sky.mw is not None:
            return None
        coo = sky.coo
        try:
            pix = SK.strdic(_dtgstr(rec, "pixsystem"), SK.PIXTYPE_LIST)
        except SolutionError:
            pix = SK.PIXTYPE_LOGICAL
        coo.pixtype = PIXTYPE_PHYSICAL if pix == PIXTYPE_PHYSICAL else SK.PIXTYPE_LOGICAL
        u = SK.strdic(_dtgstr(rec, "lngunits"), ["degrees", "radians", "hours"])
        if u > 0:
            coo.nlngunits = u
        u = SK.strdic(_dtgstr(rec, "latunits"), ["degrees", "radians"])
        if u > 0:
            coo.nlatunits = u
        projection = _dtgstr(rec, "projection")
        lngref = _dtgetd(rec, "lngref")
        latref = _dtgetd(rec, "latref")
        _n, xc, yc = _surface_coeffs(rec, "surface1")
        sx1 = gsurfit.restore(xc)
        sy1 = gsurfit.restore(yc)
        sx2 = sy2 = None
        n2, xc, yc = _surface_coeffs(rec, "surface2")
        if n2 > 0:
            try:
                sx2 = gsurfit.restore(xc)
            except (gsurfit.GsurfitError, IndexError):
                sx2 = None
            try:
                sy2 = gsurfit.restore(yc)
            except (gsurfit.GsurfitError, IndexError):
                sy2 = None
        for i in range(10):
            try:
                v = _dtgstr(rec, f"projp{i}")
            except SolutionError:
                continue
            projection += f" projp{i} = {v}"
    except (GeotranError, SolutionError, gsurfit.GsurfitError, IndexError, OSError):
        return None
    return Solution(coo, projection, lngref, latref, sx1, sy1, sx2, sy2)


# ------------------------------------------------- standard coordinates (ccstd.x)

def std_from_parameters(lngunits: int, latunits: int, projspec: str, xref, yref, xmag,
                        ymag, xrot, yrot, lngref, latref) -> Solution:
    """cc_rinit: linear surfaces from scales and rotations about a reference
    pixel, and the projection about a reference point (j2000)."""
    from . import geoxytran as GX
    from .skyctran import decwcs

    def d(v, default):
        return default if v is None else v

    m = GX.MAX_REAL
    sx1 = gsurfit.init(gsurfit.POLYNOMIAL, 2, 2, gsurfit.XNONE, -m, m, -m, m)
    sy1 = gsurfit.init(gsurfit.POLYNOMIAL, 2, 2, gsurfit.XNONE, -m, m, -m, m)
    sx1, sy1 = GX._rotmag(sx1, sy1, d(xmag, 1.0), d(ymag, 1.0), -degtorad(d(xrot, 0.0)),
                          -degtorad(d(yrot, 0.0)), False)
    xr, yr = d(xref, 0.0), d(yref, 0.0)
    sx1, sy1 = GX._xyshift(sx1, sy1, -float(gsurfit.evaluate(sx1, xr, yr)),
                           -float(gsurfit.evaluate(sy1, xr, yr)), False)
    coo = decwcs("j2000").coo
    if lngunits > 0:
        coo.nlngunits = lngunits
    if latunits > 0:
        coo.nlatunits = latunits
    _, projstr = projection(projspec)
    lr, br = d(lngref, 0.0), d(latref, 0.0)
    return Solution(coo, projstr, lr, br, sx1, sy1, mw=celwcs(coo, projstr, lr, br))


def std_from_database(database, record: str, geometry: int) -> Solution:
    """cc_init_std with a database: the record, the celestial WCS always."""
    sol = read_solution(database, record, geometry)
    if sol.coo is None:
        return sol
    sol.mw = celwcs(sol.coo, sol.projstr, sol.lngref, sol.latref)
    return sol


def do_std(sol: Solution, x: float, y: float, forward: bool):
    """cc_do_std: pixels to standard coordinates through the surfaces, or
    back by Newton's method on their sum."""
    sx1, sy1, sx2, sy2 = sol.sx1, sol.sy1, sol.sx2, sol.sy2
    if forward:
        xt = float(gsurfit.evaluate(sx1, x, y))
        if sx2 is not None:
            xt = xt + float(gsurfit.evaluate(sx2, x, y))
        yt = float(gsurfit.evaluate(sy1, x, y))
        if sy2 is not None:
            yt = yt + float(gsurfit.evaluate(sy2, x, y))
        return xt, yt
    newsx = sx1 if sx2 is None else gsurfit.add(sx1, sx2)
    newsy = sy1 if sy2 is None else gsurfit.add(sy1, sy2)
    xt, yt = x / 1.0, y / 1.0
    niter = 0
    while True:
        f = float(gsurfit.evaluate(newsx, xt, yt)) - x
        fx = _der(newsx, xt, yt, 1, 0)
        fy = _der(newsx, xt, yt, 0, 1)
        g = float(gsurfit.evaluate(newsy, xt, yt)) - y
        gx = _der(newsy, xt, yt, 1, 0)
        gy = _der(newsy, xt, yt, 0, 1)
        denom = np.float64(fx * gy - fy * gx)
        with np.errstate(all="ignore"):
            dx = float((-f * gy + g * fy) / denom)
            dy = float((-g * fx + f * gx) / denom)
        xt = xt + dx
        yt = yt + dy
        if max(abs(dx), abs(dy), abs(f), abs(g)) < 1.0e-5:
            break
        niter += 1
        if niter >= 20:
            break
    return xt, yt


def std_text(text: str, sol: Solution, forward: bool, polar: bool, columns, lngunits: int,
             latunits: int, formats, min_sigdigits: int, name: str, warn=None) -> str:
    """cc_transform_std. columns: x, y, lng, lat; formats: the four given."""
    coo = sol.coo
    tlng = lngunits if lngunits > 0 else (SK.HOURS if coo is None else coo.nlngunits)
    tlat = latunits if latunits > 0 else (SK.DEGREES if coo is None else coo.nlatunits)

    def sky(units):
        if forward:
            return "%10.3f"
        return {SK.HOURS: "%12.2h", SK.DEGREES: "%11.1h",
                SK.RADIANS: "%13.7g"}.get(units, "%10.3f")

    xf, yf, lf, bf = formats
    fmts = [xf or "%10.3f", yf or "%10.3f", lf or sky(tlng), bf or sky(tlat)]
    xc, yc, lc, bc = columns
    ct = None
    if sol.mw is not None:
        ct = (mwctran.sctran(sol.mw, "world", "logical", [1, 2]) if forward
              else mwctran.sctran(sol.mw, "logical", "world", [1, 2]))
    out = []
    for nline, raw in enumerate(text.splitlines(keepends=True), start=1):
        if not raw.endswith("\n"):
            raw += "\n"
        stripped = raw.lstrip(" \t")
        if stripped.startswith("#") or stripped.strip("\n") == "" or ct is None:
            out.append(raw)
            continue
        line = liststr.detab(raw)
        pos = liststr.find_fields(line)
        nfields = len(pos) - 1
        if max(lc, bc, xc, yc) > nfields:
            if warn:
                warn(f"Not enough fields in file {name} line {nline}")
            out.append(line)
            continue
        vals = []
        for col, label in ((lc, "lng / xi"), (bc, "lat / eta"), (xc, "x / r"),
                           (yc, "y / theta")):
            v, ns = liststr.get_num(liststr.field(line, pos, col), True)
            if v is None:
                if warn:
                    warn(f"Bad {label} value in file '{name}' at line {nline}:")
                break
            vals.append((float(v), ns))
        if len(vals) < 4:
            out.append(line)
            continue
        (lngd, nl), (latd, nb), (xd, nx), (yd, ny) = vals
        if forward:
            tlngd, tlatd = _todeg(lngd, tlng), _todeg(latd, tlat)
            txd, tyd = xd, yd
        elif polar:
            tlngd = lngd * math.cos(degtorad(latd)) / 3600.0
            tlatd = lngd * math.sin(degtorad(latd)) / 3600.0
            txd = xd * math.cos(degtorad(yd))
            tyd = xd * math.sin(degtorad(yd))
        else:
            tlngd, tlatd = lngd / 3600.0, latd / 3600.0
            txd, tyd = xd, yd
        lngd, latd = ct.c2(tlngd, tlatd)
        xd, yd = do_std(sol, txd, tyd, forward)
        if not forward:
            v = [xd, yd, _fromdeg(lngd, tlng), _fromdeg(latd, tlat)]
        elif polar:
            r = math.sqrt(xd * xd + yd * yd)
            t = radtodeg(math.atan2(yd, xd))
            t = t + 360.0 if t < 0.0 else t
            rs = math.sqrt(lngd * lngd + latd * latd) * 3600.0
            ts = radtodeg(math.atan2(latd, lngd))
            ts = ts + 360.0 if ts < 0.0 else ts
            v = [r, t, rs, ts]
        else:
            v = [xd, yd, lngd * 3600.0, latd * 3600.0]
        fields = {}
        for col, val, fmt, ns in zip((xc, yc, lc, bc), v, fmts, (nx, ny, nl, nb), strict=True):
            fields[col] = (val, fmt, ns)
        out.append(liststr.pack_line(line, pos, fields, min_sigdigits))
    return "".join(out)
