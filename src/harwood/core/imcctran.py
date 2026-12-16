"""IRAF's images.imcoords.imcctran, pkg/images/imcoords/src/t_imcctran.x: an
image's celestial WCS moved to another sky system -- the reference point
transformed, and the CD matrix turned (and scaled) by the rotation a grid of
points shows between the two systems; or, for the cylindrical, conic and
other projections that cannot be rotated that way, the longpole and latpole
attributes set instead.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from . import gsurfit as gs
from . import imwcs, iraffmt, mwctran
from . import skywcs as SK
from . import slalib as sl
from .apphot_text import fprintf
from .geomap import fp_equald
from .imwcs import _mmul, _vmul
from .skyctran import Sky, decim, decwcs

DPI = 3.1415926535897932385
DTWOPI = 6.2831853071795864769
DHALFPI = 1.5707963267948966192
DRADIAN = 57.295779513082320877
PTYPE_LIST = ["z", "z", "z", "z", "z", "z", "z", "z", "z", "c", "c", "c", "c", "n", "n", "n",
              "n", "c", "c", "c", "c", "c", "c", "c", "c", "c", "x", "x", "z"]
PTYPE_ZEN, PTYPE_CYL, PTYPE_CON, PTYPE_EXP = 1, 2, 3, 4
PTYPE_NAMES = ["z", "c", "n", "x"]
degtorad, radtodeg = mwctran.degtorad, mwctran.radtodeg


class ImcctranError(ValueError):
    """The task's own errors."""


def rxyl(nx, ny, x1, x2, y1, y2):
    """rg_rxyl: a grid, x running fastest, by accumulation."""
    xstep = 0.0 if nx == 1 else (x2 - x1) / (nx - 1)
    ystep = 0.0 if ny == 1 else (y2 - y1) / (ny - 1)
    xl, yl = [], []
    y = y1
    for _j in range(ny):
        x = x1
        for _i in range(nx):
            xl.append(x)
            yl.append(y)
            x = x + xstep
        y = y + ystep
    return xl, yl


def xytoxy(mw, xl, yl, inwcs, outwcs, ax1, ax2):
    """rg_xytoxy."""
    ct = None
    if mw is not None:
        axes = [ax1, ax2] if mw.ndim >= 2 else [ax1]
        try:
            ct = mwctran.sctran(mw, inwcs, outwcs, sorted(axes))
        except (imwcs.MwcsError, np.linalg.LinAlgError):
            ct = None
    if ct is None:
        return None, list(xl), list(yl)
    # IRAF takes MW_NDIM == 2 for the two-axis branch, so a cube's 2-axis
    # transform goes through mw_c1tran, which reads y from memory never set;
    # harwood transforms both axes.
    if mw.ndim >= 2:
        xw, yw = [], []
        for x, y in zip(xl, yl, strict=True):
            a, b = ct.c2(x, y)
            xw.append(a)
            yw.append(b)
        return ct, xw, yw
    return ct, [ct.c1(x) for x in xl], list(yl)


def lltransform(cref, cin, rx, ry):
    """rg_lltransform: degrees in and out."""
    ox, oy = [], []
    swap = not cref.plngax < cref.platax
    for a, b in zip(rx, ry, strict=True):
        ilng, ilat = (degtorad(b), degtorad(a)) if swap else (degtorad(a), degtorad(b))
        olng, olat = SK.lltran(cref, cin, ilng, ilat, None, None, 0.0, 0.0)
        if swap:
            ox.append(radtodeg(olat))
            oy.append(radtodeg(olng))
        else:
            ox.append(radtodeg(olng))
            oy.append(radtodeg(olat))
    return ox, oy


def _attr_d(wp, name):
    """mw_gwattrs on axis 1, then 2, read with ctod; None when neither."""
    for axis in (1, 2):
        v = wp.gwattrs(axis, name)
        if v is not None:
            d = iraffmt.ctod(v)
            return None if d is None or d >= 1.6e308 else d
    return None


def cnpole(ra, dec, theta0, longp, latp):
    """rg_cnpole: (rap, decp)."""
    tol = 1.0e-10
    clat0, slat0 = math.cos(dec), math.sin(dec)
    cphip, sphip = math.cos(longp), math.sin(longp)
    cthe0, sthe0 = math.cos(theta0), math.sin(theta0)
    x = cthe0 * cphip
    y = sthe0
    z = math.sqrt(x * x + y * y)
    if z == 0.0:
        if slat0 != 0.0:
            raise ImcctranError("Invalid projection parameters")
        if latp is None:
            raise ImcctranError("Undefined latpole value")
        tlatp = latp
    else:
        if abs(slat0 / z) > 1.0:
            raise ImcctranError("Invalid projection parameters")
        u = math.atan2(y, x)
        v = math.acos(slat0 / z)
        latp1 = u + v
        if latp1 > DPI:
            latp1 = latp1 - DTWOPI
        elif latp1 < -DPI:
            latp1 = latp1 + DTWOPI
        latp2 = u - v
        if latp2 > DPI:
            latp2 = latp2 - DTWOPI
        elif latp2 < -DPI:
            latp2 = latp2 + DTWOPI
        maxlat = 999.0 if latp is None else latp
        if abs(maxlat - latp1) < abs(maxlat - latp2):
            tlatp = latp1 if abs(latp1) < DHALFPI + tol else latp2
        else:
            tlatp = latp2 if abs(latp2) < DHALFPI + tol else latp1
    rap = 0.0
    decp = DHALFPI - tlatp
    z = math.cos(tlatp) * clat0
    if abs(z) < tol:
        if abs(clat0) < tol:
            rap = ra
            decp = DHALFPI - theta0
        elif tlatp > 0.0:
            rap = ra + longp - DPI
            decp = 0.0
        elif tlatp < 0.0:
            rap = ra - longp
            decp = DPI
    else:
        x = (sthe0 - math.sin(tlatp) * slat0) / z
        y = sphip * cthe0 / clat0
        if x == 0.0 and y == 0.0:
            raise ImcctranError("Invalid projection parameters")
        rap = ra - math.atan2(y, x)
    if ra >= 0.0:
        if rap < 0.0:
            rap = rap + DTWOPI
    elif rap > 0.0:
        rap = rap - DTWOPI
    return rap, decp


def celtonat(ra, dec, rap, decp, longpole):
    """rg_celtonat: (phi, theta)."""
    x = math.sin(dec) * math.sin(decp) - math.cos(dec) * math.cos(decp) * math.cos(ra - rap)
    if abs(x) < 1.0e-5:
        x = -math.cos(dec + decp) + math.cos(dec) * math.cos(decp) * (1.0 - math.cos(ra - rap))
    y = -math.cos(dec) * math.sin(ra - rap)
    dphi = math.atan2(y, x) if x != 0.0 or y != 0.0 else ra - rap - DPI
    phi = longpole + dphi
    if phi > DPI:
        phi = phi - DTWOPI
    elif phi < -DPI:
        phi = phi + DTWOPI
    if sl.dmod(ra - rap, DPI) == 0.0:
        theta = dec + math.cos(ra - rap) * decp
        if theta > DHALFPI:
            theta = DPI - theta
        if theta < -DHALFPI:
            theta = -DPI - theta
    else:
        z = (math.sin(dec) * math.cos(decp)
             + math.cos(dec) * math.sin(decp) * math.cos(ra - rap))
        if abs(z) > 0.99:
            theta = math.copysign(math.acos(math.sqrt(x * x + y * y)), z)
        else:
            theta = math.asin(z)
    return phi, theta


def longpole(mw, cin, cout, ilng, ilat):
    """rg_longpole: (usecd, the input's longpole and latpole as the
    attributes give them or None, the new ones)."""
    projection = cin.wtype if cin.wtype > 0 else SK.WTYPE_LIN
    letter = PTYPE_LIST[projection - 1] if projection <= len(PTYPE_LIST) else "z"
    ptype = PTYPE_NAMES.index(letter) + 1
    wp = mw.wcs
    tilngpole = _attr_d(wp, "longpole")
    tilatpole = _attr_d(wp, "latpole")
    thetaa = _attr_d(wp, "projp1")
    ilngpole, ilatpole = tilngpole, tilatpole
    if ptype == PTYPE_ZEN:
        theta0, usecd = DHALFPI, True
    elif ptype == PTYPE_CYL:
        theta0, usecd = 0.0, False
    elif ptype == PTYPE_CON:
        if thetaa is None:
            raise ImcctranError("Invalid conic projection parameter thetaa")
        theta0, usecd = thetaa / DRADIAN, False
    else:
        theta0, usecd = DHALFPI, False
    tilng = ilng / DRADIAN
    tilat = ilat / DRADIAN
    tilngpole = ((DPI if tilat < theta0 else 0.0) if tilngpole is None
                 else tilngpole / DRADIAN)
    if tilatpole is not None:
        tilatpole = tilatpole / DRADIAN
    if ptype in (PTYPE_ZEN, PTYPE_EXP):
        tilngp, tilatp = tilng, DHALFPI - tilat
    else:
        tilngp, tilatp = cnpole(tilng, tilat, theta0, tilngpole, tilatpole)
    ntilng, ntilat = lltransform(cout, cin, [0.0], [90.0])
    olngpole, olatpole = celtonat(ntilng[0] / DRADIAN, ntilat[0] / DRADIAN, tilngp, tilatp,
                                  tilngpole)
    return usecd, ilngpole, ilatpole, olngpole * DRADIAN, olatpole * DRADIAN


def lcoeffd(sx, sy):
    """geo_lcoeffd for polynomial planes: (xshift, yshift, xscale, yscale,
    xrot, yrot)."""
    xc, yc = [float(v) for v in sx.coeff], [float(v) for v in sy.coeff]
    nxx, nxy, nyx, nyy = sx.nxcoeff, sx.nycoeff, sy.nxcoeff, sy.nycoeff
    xshift = xc[0] + xc[1] * 0.0 / 1.0 + xc[2] * 0.0 / 1.0
    yshift = yc[0] + yc[1] * 0.0 / 1.0 + yc[2] * 0.0 / 1.0
    a = xc[1] / 1.0 if nxx > 1 else 0.0
    b = xc[nxx] / 1.0 if nxy > 1 else 0.0
    c = yc[1] / 1.0 if nyx > 1 else 0.0
    d = yc[nyx] / 1.0 if nyy > 1 else 0.0
    xscale = math.sqrt(a * a + c * c)
    yscale = math.sqrt(b * b + d * d)
    xrot = 0.0 if fp_equald(a, 0.0) and fp_equald(c, 0.0) else radtodeg(math.atan2(-c, a))
    if xrot < 0.0:
        xrot = xrot + 360.0
    yrot = 0.0 if fp_equald(b, 0.0) and fp_equald(d, 0.0) else radtodeg(math.atan2(b, d))
    if yrot < 0.0:
        yrot = yrot + 360.0
    return xshift, yshift, xscale, yscale, xrot, yrot


def cdfit(xref, yref, xin, yin):
    """rg_cdfit / rg_ffit: (ok, xscale, yscale, xrot, yrot)."""
    xmin, xmax = min(xref), max(xref)
    ymin, ymax = min(yref), max(yref)
    sx = gs.init(gs.POLYNOMIAL, 2, 2, gs.XNONE, xmin, xmax, ymin, ymax)
    xier = gs.fit(sx, xref, yref, xin, [1.0] * len(xref))
    sy = gs.init(gs.POLYNOMIAL, 2, 2, gs.XNONE, xmin, xmax, ymin, ymax)
    yier = gs.fit(sy, xref, yref, yin, [1.0] * len(xref))
    if xier != gs.OK or yier != gs.OK:
        return False, None, None, None, None
    _xs, _ys, xmag, ymag, xrot, yrot = lcoeffd(sx, sy)
    return True, xmag, ymag, xrot, yrot


def _f(m, a, b):
    """Fortran m[a, b] of a row-form matrix."""
    return m[b - 1, a - 1]


def mwxyrot(mw, xmag, ymag, xtheta, ytheta, icd, ax1, ax2):
    """rg_mwxyrot: the CD matrix turned and scaled in the plane of ax1, ax2
    (physical axes)."""
    tx, ty = degtorad(xtheta), degtorad(ytheta)
    costx, sintx = math.cos(tx), math.sin(tx)
    costy, sinty = math.cos(ty), math.sin(ty)
    ocd = icd.copy()
    ocd[ax1 - 1, ax1 - 1] = (xmag * costx * _f(icd, ax1, ax1)
                             - xmag * sintx * _f(icd, ax2, ax1))
    ocd[ax1 - 1, ax2 - 1] = (ymag * sinty * _f(icd, ax1, ax1)
                             + ymag * costy * _f(icd, ax2, ax1))
    ocd[ax2 - 1, ax1 - 1] = (xmag * costx * _f(icd, ax1, ax2)
                             - xmag * sintx * _f(icd, ax2, ax2))
    ocd[ax2 - 1, ax2 - 1] = (ymag * sinty * _f(icd, ax1, ax2)
                             + ymag * costy * _f(icd, ax2, ax2))
    return ocd


def rmsdiff(a, b):
    """rg_rmsdiff."""
    s = 0.0
    for x, y in zip(a, b, strict=True):
        s = s + (x - y) ** 2
    return None if len(a) <= 1 else math.sqrt(s / (len(a) - 1))


def wcsshow(label, ltv, ltm, w, r, cd, ndim, lpole, latpole) -> str:
    """rg_wcsshow."""
    out = f"{label} wcs\n"
    out += "    Axis   " + "".join(fprintf("%10d  ", i) for i in range(1, ndim + 1)) + "\n"
    out += "    Crval  " + "".join(fprintf("%10.4f  ", float(v)) for v in w) + "\n"
    out += "    Crpix  " + "".join(fprintf("%10.2f  ", float(v)) for v in r) + "\n"
    for i in range(1, ndim + 1):
        out += fprintf("    Cd %d   ", i)
        out += "".join(fprintf("%10.4g  ", float(cd[i - 1, j - 1]))
                       for j in range(1, ndim + 1)) + "\n"
    out += "    Poles  " + fprintf("%10.4f  %10.4f\n", lpole, latpole) + "\n"
    return out


def saveim_sky(coo, mw, header) -> None:
    """sk_saveim."""
    put = imwcs._put
    wp = mw.wcs

    def delete(key):
        if key in header:
            del header[key]

    if coo.ctype == SK.EQUATORIAL:
        wp.swattrs(coo.plngax, "axtype", "ra")
        wp.swattrs(coo.platax, "axtype", "dec")
        name = {SK.FK4: "FK4", SK.FK4NOE: "FK4NOE", SK.FK5: "FK5", SK.ICRS: "ICRS",
                SK.GAPPT: "GAPPT"}.get(coo.radecsys)
        if name:
            put(header, "RADECSYS", name)
        if coo.radecsys in (SK.FK4, SK.FK4NOE):
            put(header, "EQUINOX", float(coo.equinox))
            put(header, "MJD-WCS", float(coo.epoch))
        elif coo.radecsys in (SK.FK5, SK.ICRS):
            put(header, "EQUINOX", float(coo.equinox))
            delete("MJD-WCS")
        elif coo.radecsys == SK.GAPPT:
            delete("EQUINOX")
            put(header, "MJD-WCS", float(coo.epoch))
    elif coo.ctype == SK.ECLIPTIC:
        wp.swattrs(coo.plngax, "axtype", "elon")
        wp.swattrs(coo.platax, "axtype", "elat")
        delete("RADECSYS")
        delete("EQUINOX")
        put(header, "MJD-WCS", float(coo.epoch))
    elif coo.ctype in (SK.GALACTIC, SK.SUPERGALACTIC):
        lng, lat = ("glon", "glat") if coo.ctype == SK.GALACTIC else ("slon", "slat")
        wp.swattrs(coo.plngax, "axtype", lng)
        wp.swattrs(coo.platax, "axtype", lat)
        delete("RADECSYS")
        delete("EQUINOX")
        delete("MJD-WCS")


def ctypeim(coo, header) -> None:
    """sk_ctypeim."""
    put = imwcs._put
    k1, k2 = f"CTYPE{coo.plngax}", f"CTYPE{coo.platax}"
    if coo.wtype <= 0 or coo.wtype == SK.WTYPE_LIN:
        put(header, k1, "LINEAR")
        put(header, k2, "LINEAR")
        return
    wt = SK.WTYPE_LIST[coo.wtype - 1] if coo.wtype <= len(SK.WTYPE_LIST) else "tan"
    wt = wt.upper()
    pair = {SK.EQUATORIAL: ("RA---", "DEC--"), SK.ECLIPTIC: ("ELON-", "ELAT-"),
            SK.GALACTIC: ("GLON-", "GLAT-"),
            SK.SUPERGALACTIC: ("SLON-", "SLAT-")}.get(coo.ctype)
    if pair is None:
        put(header, k1, "LINEAR")
        put(header, k2, "LINEAR")
        return
    put(header, k1, f"{pair[0]}{wt:>3s}")
    put(header, k2, f"{pair[1]}{wt:>3s}")


def _gw(mw):
    wp = mw.wcs
    n = mw.ndim
    r = np.zeros(n) if wp.r is None else np.array(wp.r, dtype=float)
    w = np.zeros(n) if wp.w is None else np.array(wp.w, dtype=float)
    cd = np.eye(n) if wp.cd is None else np.array(wp.cd, dtype=float)
    return r, w, cd


def _sw(mw, r, w, cd):
    wp = mw.wcs
    wp.r, wp.w, wp.cd = np.array(r, dtype=float), np.array(w, dtype=float), \
        np.array(cd, dtype=float)


def one(name: str, header, outsystem: str, nx: int, ny: int, uselp: bool, verbose: bool,
        update: bool):
    """One image of t_imcctran: (printed text, whether to go on to the next
    image, whether the header changed)."""
    out = []
    if verbose:
        out.append(f"INPUT IMAGE: {name}\n")
    insystem = f"{name} logical"
    cin: Sky = decim(name, header, "", "logical")
    if verbose:
        if cin.stat == SK.ERR or cin.mw is None:
            out.append("Error decoding the input coordinate system\n")
        out.append(SK.iiwrite("Insystem", insystem, cin.mw, cin.coo, comment=False))
    if cin.stat == SK.ERR or cin.mw is None:
        return "".join(out), True, False
    cout: Sky = decwcs(outsystem, cin.coo)
    if verbose:
        if cout.stat == SK.ERR or cout.mw is not None:
            out.append("Error decoding the output coordinate system\n")
        out.append(SK.iiwrite("Outsystem", outsystem, cout.mw, cout.coo, comment=False))
    if cout.stat == SK.ERR or cout.mw is not None:
        return "".join(out), False, False

    mw = cin.mw
    ci, co = cin.coo, cout.coo
    ndim = mw.ndim
    ltm, ltv = mw.ltm.copy(), mw.ltv.copy()
    r, w, cd = _gw(mw)
    nr = _vmul(ltm, r)
    nr = nr + ltv
    iltm = imwcs.invertd(ltm)
    ncd = _mmul(cd, iltm)
    ix, iy = rxyl(nx, ny, 1.0, float(ci.nlngax), 1.0, float(ci.nlatax))
    _ctin, ilng, ilat = xytoxy(mw, ix, iy, "logical", "world", ci.xlax, ci.ylax)
    olng, olat = lltransform(ci, co, ilng, ilat)
    if ci.plngax < ci.platax:
        tilng, tilat = w[ci.plngax - 1], w[ci.platax - 1]
    else:
        tilng, tilat = w[ci.platax - 1], w[ci.plngax - 1]
    usecd, olp, olatp, nlp, nlatp = longpole(mw, ci, co, float(tilng), float(tilat))
    if uselp:
        usecd = False
    if verbose and not update:
        out.append("\n")
        out.append(wcsshow("Current", ltv, ltm, w, nr, ncd, ndim, olp, olatp))
    t = lltransform(ci, co, [float(tilng)], [float(tilat)])
    tolng, tolat = t[0][0], t[1][0]
    if co.plngax < co.platax:
        w[co.plngax - 1], w[co.platax - 1] = tolng, tolat
    else:
        w[co.plngax - 1], w[co.platax - 1] = tolat, tolng
    mwout = copy.deepcopy(mw)
    _sw(mwout, r, w, cd)
    if usecd:
        _ct, ox, oy = xytoxy(mwout, olng, olat, "world", "logical", co.xlax, co.ylax)
        ix = [v - nr[ci.xlax - 1] for v in ix]
        iy = [v - nr[ci.ylax - 1] for v in iy]
        ox = [v - nr[co.xlax - 1] for v in ox]
        oy = [v - nr[co.ylax - 1] for v in oy]
        ok, xscale, yscale, xrot, yrot = cdfit(ix, iy, ox, oy)
    else:
        ok, xscale, yscale, xrot, yrot = True, 1.0, 1.0, 0.0, 0.0
    changed = False
    if not ok:
        out.append("Error fitting the scaling factors angle\n")
        return "".join(out), True, False
    if usecd:
        phys = sorted([co.xlax, co.ylax])
        cd = mwxyrot(mwout, xscale, yscale, xrot, yrot, ncd, phys[0], phys[1])
        ncd = _mmul(cd, ltm)
        iltm = imwcs.invertd(ltm)
        r = nr - ltv
        jr = _vmul(iltm, r)
        _sw(mwout, jr, w, ncd)
    else:
        wp = mwout.wcs
        wp.swattrs(co.plngax, "longpole", iraffmt.printf(nlp, "g", double=True))
        wp.swattrs(co.platax, "latpole", iraffmt.printf(nlatp, "g", double=True))
        cd = ncd.copy()
    xrms = yrms = None
    if verbose:
        _ct, ox, oy = xytoxy(mwout, olng, olat, "world", "logical", co.xlax, co.ylax)
        if usecd:
            ix = [v + nr[co.xlax - 1] for v in ix]
            iy = [v + nr[co.ylax - 1] for v in iy]
        xrms = rmsdiff(ox, ix)
        yrms = rmsdiff(oy, iy)
    if update:
        saveim_sky(co, mwout, header)
        imwcs.saveim(mwout, header)
        changed = True
    elif verbose:
        if usecd:
            out.append(wcsshow("New", ltv, ltm, w, nr, cd, ndim, olp, olatp))
        else:
            out.append(wcsshow("New", ltv, ltm, w, nr, cd, ndim, nlp, nlatp))
    if verbose:
        out.append(fprintf("Crval%d,%d: %h, %h -> %h, %h dd:mm:ss.s\n", co.plngax,
                           co.platax, float(tilng), float(tilat), tolng, tolat))
        out.append(fprintf("    Scaling: Xmag: %0.6f Ymag: %0.6f ", xscale, yscale))
        out.append(fprintf("Xrot: %0.3f Yrot: %0.3f degrees\n", xrot, yrot))
        out.append(fprintf("    Rms: X fit: %0.7g pixels  Y fit: %0.7g pixels\n", xrms,
                           yrms))
        out.append("\n")
    if update:
        ctypeim(co, header)
    return "".join(out), True, changed
