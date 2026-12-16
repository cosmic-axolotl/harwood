"""IRAF's coordinate transformations between the systems of an MWCS:
mw_sctran, mw_ctrand, mw_c2trand, mw_c1trand and the function drivers
(sys/mwcs/wf*.x), on the Mwcs that core.imwcs.loadim builds.

As IRAF computes them:

- the linear part is folded once, in mw_sctran's order: the input system's CD
  inverted (LAPACK, as mw_invertd), its W subtracted -- but not on the axes of a
  projection, which takes W itself -- then the output's CD and R, W added and,
  on a projection's axes, taken away again ((W + x) - W, rounding and all);
- a transformation with no function is LNR when its matrix is diagonal (one
  multiply and add per axis) and LRO otherwise; mw_ctran and mw_c2tran sum an
  LRO's terms in different orders, and both are kept;
- DEGTORAD and RADTODEG divide and multiply by math.h's RADIAN, a single
  precision constant.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .imwcs import Mwcs, MwcsError, System, _mmul, _vmul, invertd

RADIAN = float(np.float32(57.295779513082320877))
EPSILOND = 2.2204460492503131e-16
LNR, LRO, GEN = 1, 2, 3


def degtorad(x: float) -> float:
    return x / RADIAN


def radtodeg(x: float) -> float:
    return x * RADIAN


# --------------------------------------------------------------- functions


@dataclass
class Call:
    """An FC descriptor: one function applied to some axes of the transform."""

    ct: CTran
    wcs: System
    name: str
    axes: list                      # FC_AXIS: indices (0-based) into ct.axis
    forward: bool
    data: dict = field(default_factory=dict)

    def phys(self, i: int) -> int:
        """CT_AXIS(ct, FC_AXIS(fc, i)), 1-based physical axis."""
        return self.ct.axis[self.axes[i]]


def _decaxis(fc: Call) -> tuple[int, int]:
    """wf_decaxis: 0-based ira, idec within the call."""
    if len(fc.axes) != 2:
        raise MwcsError("A projection WCS requires 2 axes")
    ira = idec = -1
    for i in range(2):
        axtype = fc.wcs.gwattrs(fc.phys(i), "axtype")
        if axtype is None:
            continue
        axtype = axtype[:4].lower()
        if axtype == "ra" or axtype[1:] == "lon":
            ira, idec = i, 1 - i
            break
        if axtype == "dec" or axtype[1:] == "lat":
            ira, idec = 1 - i, i
            break
    if idec < 0:
        raise MwcsError("DEC/xLAT axis must be specified for a projection WCS")
    return ira, idec


def _w(fc: Call) -> list[float]:
    w = fc.wcs.w
    return [float(w[fc.phys(i) - 1]) for i in range(2)]


def _init_zenithal(fc: Call) -> None:
    """wf_tan_init, wf_sin_init, wf_arc_init."""
    fc.data["ira"], fc.data["idec"] = _decaxis(fc)
    fc.data["w"] = _w(fc)
    dec = degtorad(fc.data["w"][fc.data["idec"]])
    fc.data["cosdec"] = math.cos(dec)
    fc.data["sindec"] = math.sin(dec)


def _celestial(fc: Call, x: float, y: float, z: float, w: list) -> None:
    """The common tail of the zenithal forward transforms."""
    ira, idec = fc.data["ira"], fc.data["idec"]
    ra = 0.0 if (x == 0.0 and y == 0.0) else math.atan2(y, x)
    dec = math.atan2(z, math.sqrt(x * x + y * y))
    dec = radtodeg(dec)
    ra = radtodeg(ra) + fc.data["w"][ira]
    if ra < 0:
        ra = ra + 360.0
    elif ra > 360.0:
        ra = ra - 360.0
    w[ira] = ra
    w[idec] = dec


def _tan_fwd(fc: Call, p: list) -> list:
    ira, idec = fc.data["ira"], fc.data["idec"]
    xi = degtorad(p[ira])
    eta = degtorad(p[idec])
    x = fc.data["cosdec"] - eta * fc.data["sindec"]
    y = xi
    z = fc.data["sindec"] + eta * fc.data["cosdec"]
    w = [0.0, 0.0]
    _celestial(fc, x, y, z, w)
    return w


def _radec(fc: Call, w: list):
    ira, idec = fc.data["ira"], fc.data["idec"]
    ra = degtorad(w[ira] - fc.data["w"][ira])
    dec = degtorad(w[idec])
    return math.cos(ra), math.sin(ra), math.cos(dec), math.sin(dec)


def _tan_inv(fc: Call, w: list) -> list:
    ira, idec = fc.data["ira"], fc.data["idec"]
    cosra, sinra, cosdec, sindec = _radec(fc, w)
    cosdist = sindec * fc.data["sindec"] + cosdec * fc.data["cosdec"] * cosra
    xi = cosdec * sinra / cosdist
    eta = (sindec * fc.data["cosdec"] - cosdec * fc.data["sindec"] * cosra) / cosdist
    p = [0.0, 0.0]
    p[ira] = radtodeg(xi)
    p[idec] = radtodeg(eta)
    return p


def _sin_fwd(fc: Call, p: list) -> list:
    ira, idec = fc.data["ira"], fc.data["idec"]
    xi = degtorad(p[ira])
    eta = degtorad(p[idec])
    v1 = 1.0 - xi * xi - eta * eta
    v1 = math.sqrt(1.0 - xi * xi - eta * eta) if v1 > 0.0 else 0.0
    x = v1 * fc.data["cosdec"] - eta * fc.data["sindec"]
    y = xi
    z = v1 * fc.data["sindec"] + eta * fc.data["cosdec"]
    w = [0.0, 0.0]
    _celestial(fc, x, y, z, w)
    return w


def _sin_inv(fc: Call, w: list) -> list:
    ira, idec = fc.data["ira"], fc.data["idec"]
    cosra, sinra, cosdec, sindec = _radec(fc, w)
    xi = cosdec * sinra
    eta = sindec * fc.data["cosdec"] - cosdec * fc.data["sindec"] * cosra
    p = [0.0, 0.0]
    p[ira] = radtodeg(xi)
    p[idec] = radtodeg(eta)
    return p


def _arc_fwd(fc: Call, p: list) -> list:
    ira, idec = fc.data["ira"], fc.data["idec"]
    xi = degtorad(p[ira])
    eta = degtorad(p[idec])
    theta = math.sqrt(xi * xi + eta * eta)
    if theta == 0.0:
        v = (1.0, 0.0, 0.0)
    else:
        v = (math.cos(theta), math.sin(theta) / theta * xi, math.sin(theta) / theta * eta)
    x = v[0] * fc.data["cosdec"] - v[2] * fc.data["sindec"]
    y = v[1]
    z = v[0] * fc.data["sindec"] + v[2] * fc.data["cosdec"]
    w = [0.0, 0.0]
    _celestial(fc, x, y, z, w)
    return w


def _arc_inv(fc: Call, w: list) -> list:
    ira, idec = fc.data["ira"], fc.data["idec"]
    cosra, sinra, cosdec, sindec = _radec(fc, w)
    theta = math.acos(sindec * fc.data["sindec"] + cosdec * fc.data["cosdec"] * cosra)
    r = 1.0 if theta == 0.0 else theta / math.sin(theta)
    xi = r * cosdec * sinra
    eta = r * (sindec * fc.data["cosdec"] - cosdec * fc.data["sindec"] * cosra)
    p = [0.0, 0.0]
    p[ira] = radtodeg(xi)
    p[idec] = radtodeg(eta)
    return p


# name: (init, forward, inverse)
DPI = 3.1415926535897932385
DTWOPI = 6.2831853071795864769
DHALFPI = 1.5707963267948966192
DRADIAN = 57.295779513082320877


def _attr(fc: Call, name: str):
    """mw_gwattrs on the RA axis, then the DEC axis, read by ctod; None when
    neither has it or it is not a number."""
    from . import iraffmt

    for i in (fc.data["ira"], fc.data["idec"]):
        v = fc.wcs.gwattrs(fc.phys(i), name)
        if v is not None:
            d = iraffmt.ctod(v)
            return None if d is None else d
    return None


def _dmod(x, y):
    from .slalib import dmod

    return dmod(x, y)


def _init_car(fc: Call) -> None:
    """wf_car_init."""
    tol = 1.0e-10
    fc.data["ira"], fc.data["idec"] = ira, idec = _decaxis(fc)
    fc.data["w"] = w = _w(fc)
    longp = _attr(fc, "longpole")
    latpole = _attr(fc, "latpole")
    ro = _attr(fc, "ro")
    rodeg = 180.0 / DPI if ro is None else ro
    dec = w[idec] / DRADIAN
    theta0 = 0.0
    longp = (DPI if dec < theta0 else 0.0) if longp is None else longp / DRADIAN
    clat0, slat0 = math.cos(dec), math.sin(dec)
    cphip, sphip = math.cos(longp), math.sin(longp)
    cthe0, sthe0 = math.cos(theta0), math.sin(theta0)
    x = cthe0 * cphip
    y = sthe0
    z = math.sqrt(x * x + y * y)
    if z == 0.0:
        if slat0 != 0.0:
            raise MwcsError("WF_CAR_INIT: Invalid projection parameters")
        latp = 999.0 if latpole is None else latpole / DRADIAN
    else:
        if abs(slat0 / z) > 1.0:
            raise MwcsError("WF_CAR_INIT: Invalid projection parameters")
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
        maxlat = 999.0 if latpole is None else latpole / DRADIAN
        if abs(maxlat - latp1) < abs(maxlat - latp2):
            latp = latp1 if abs(latp1) < DHALFPI + tol else latp2
        else:
            latp = latp2 if abs(latp2) < DHALFPI + tol else latp1
    natra = 0.0
    natdec = DHALFPI - latp
    z = math.cos(latp) * clat0
    if abs(z) < tol:
        if abs(clat0) < tol:
            natra = w[ira] / DRADIAN
            natdec = DHALFPI - theta0
        elif latp > 0.0:
            natra = w[ira] / DRADIAN + longp - DPI
            natdec = 0.0
        elif latp < 0.0:
            natra = w[ira] / DRADIAN - longp
            natdec = DPI
    else:
        x = (sthe0 - math.sin(latp) * slat0) / z
        y = sphip * cthe0 / clat0
        if x == 0.0 and y == 0.0:
            raise MwcsError("WF_CAR_INIT: Invalid projection parameters")
        natra = w[ira] / DRADIAN - math.atan2(y, x)
    if w[ira] >= 0.0:
        if natra < 0.0:
            natra = natra + DTWOPI
    elif natra > 0.0:
        natra = natra - DTWOPI
    if abs(latp) > DHALFPI + tol:
        raise MwcsError("WF_CAR_INIT: Invalid projection parameters")
    fc.data.update(longp=longp, natra=natra, natdec=natdec, cosdec=math.cos(natdec),
                   sindec=math.sin(natdec), rodeg=rodeg, recrodeg=1.0 / rodeg,
                   sphtol=1.0e-5)


def _car_fwd(fc: Call, p: list) -> list:
    """wf_car_fwd."""
    d = fc.data
    ira, idec = d["ira"], d["idec"]
    phi = d["recrodeg"] * p[ira]
    theta = d["recrodeg"] * p[idec]
    costhe, sinthe = math.cos(theta), math.sin(theta)
    dphi = phi - d["longp"]
    cosphi, sinphi = math.cos(dphi), math.sin(dphi)
    x = sinthe * d["sindec"] - costhe * d["cosdec"] * cosphi
    if abs(x) < d["sphtol"]:
        x = -math.cos(theta + d["natdec"]) + costhe * d["cosdec"] * (1.0 - cosphi)
    y = -costhe * sinphi
    dlng = math.atan2(y, x) if x != 0.0 or y != 0.0 else dphi + DPI
    ra = (d["natra"] + dlng) * DRADIAN
    if d["natra"] >= 0.0:
        if ra < 0.0:
            ra = ra + 360.0
    elif ra > 0.0:
        ra = ra - 360.0
    if ra > 360.0:
        ra = ra - 360.0
    elif ra < -360.0:
        ra = ra + 360.0
    if _dmod(dphi, DPI) == 0.0:
        dec = (theta + cosphi * d["natdec"]) * DRADIAN
        if dec > 90.0:
            dec = 180.0 - dec
        if dec < -90.0:
            dec = -180.0 - dec
    else:
        z = sinthe * d["cosdec"] + costhe * d["sindec"] * cosphi
        if abs(z) > 0.99:
            if z >= 0.0:
                dec = math.acos(math.sqrt(x * x + y * y)) * DRADIAN
            else:
                dec = -math.acos(math.sqrt(x * x + y * y)) * DRADIAN
        else:
            dec = math.asin(z) * DRADIAN
    w = [0.0, 0.0]
    w[ira], w[idec] = ra, dec
    return w


def _car_inv(fc: Call, w: list) -> list:
    """wf_car_inv."""
    d = fc.data
    ira, idec = d["ira"], d["idec"]
    ra = w[ira] / DRADIAN - d["natra"]
    dec = w[idec] / DRADIAN
    cosra, sinra = math.cos(ra), math.sin(ra)
    cosdec, sindec = math.cos(dec), math.sin(dec)
    x = sindec * d["sindec"] - cosdec * d["cosdec"] * cosra
    if abs(x) < d["sphtol"]:
        x = -math.cos(dec + d["natdec"]) + cosdec * d["cosdec"] * (1.0 - cosra)
    y = -cosdec * sinra
    dphi = math.atan2(y, x) if x != 0.0 or y != 0.0 else ra - DPI
    phi = d["longp"] + dphi
    if phi > DPI:
        phi = phi - DTWOPI
    elif phi < -DPI:
        phi = phi + DTWOPI
    if _dmod(ra, DPI) == 0.0:
        theta = dec + cosra * d["natdec"]
        if theta > DHALFPI:
            theta = DPI - theta
        if theta < -DHALFPI:
            theta = -DPI - theta
    else:
        z = sindec * d["cosdec"] + cosdec * d["sindec"] * cosra
        if abs(z) > 0.99:
            if z >= 0.0:
                theta = math.acos(math.sqrt(x * x + y * y))
            else:
                theta = -math.acos(math.sqrt(x * x + y * y))
        else:
            theta = math.asin(z)
    p = [0.0, 0.0]
    p[ira] = d["rodeg"] * phi
    p[idec] = d["rodeg"] * theta
    return p


# ------------------------------------------------- tnx (wftnx.x, wfgsurfit.x)


@dataclass
class WfSurface:
    """wf_gsrestore's surface: the driver's own evaluator, kept apart from
    core.gsurfit because its sums run in their own order."""

    type: int
    xorder: int
    yorder: int
    xterms: int
    ncoeff: int
    xrange: float
    xmaxmin: float
    yrange: float
    ymaxmin: float
    coeff: list


def wf_gsrestore(fit: list) -> WfSurface:
    xorder = round(fit[1])
    if xorder < 1:
        raise MwcsError("WF_GSRESTORE: Illegal x order.")
    yorder = round(fit[2])
    if yorder < 1:
        raise MwcsError("WF_GSRESTORE: Illegal y order.")
    xmin, xmax, ymin, ymax = fit[4], fit[5], fit[6], fit[7]
    if xmax <= xmin:
        raise MwcsError("WF_GSRESTORE: Illegal x range.")
    if ymax <= ymin:
        raise MwcsError("WF_GSRESTORE: Illegal y range.")
    kind = round(fit[0])
    if kind not in (1, 2, 3):
        raise MwcsError("WF_GSRESTORE: Unknown surface type.")
    xterms = int(fit[3])
    if xterms == 0:
        ncoeff = xorder + yorder - 1
    elif xterms == 2:
        order = min(xorder, yorder)
        ncoeff = xorder * yorder - order * (order - 1) // 2
    else:
        ncoeff = xorder * yorder
    coeff = [float(v) for v in fit[8:8 + ncoeff]]
    if len(coeff) < ncoeff:
        raise MwcsError("WF_GSRESTORE: too few coefficients.")
    return WfSurface(kind, xorder, yorder, xterms, ncoeff, 2.0 / (xmax - xmin),
                     -(xmax + xmin) / 2.0, 2.0 / (ymax - ymin), -(ymax + ymin) / 2.0, coeff)


def wf_gsopen(atstr: str) -> WfSurface | None:
    """wf_gsopen: the attribute's numbers, as far as ctod reads them."""
    from . import iraffmt

    coeff = []
    for word in atstr.split():
        d = iraffmt.ctod(word)
        if d is None:
            break
        coeff.append(d)
    if not coeff:
        return None
    try:
        return wf_gsrestore(coeff)
    except (MwcsError, IndexError):
        return None


def _wf_basis(kind: int, x: float, order: int, k1: float, k2: float) -> list:
    b = [1.0]
    if order == 1:
        return b
    if kind == 3:
        b.append(x)
        for _ in range(3, order + 1):
            b.append(x * b[-1])
        return b
    xnorm = (x + k1) * k2
    b.append(xnorm)
    for i in range(3, order + 1):
        if kind == 2:
            ri = float(i)
            b.append(((2. * ri - 3.) * xnorm * b[i - 2] - (ri - 2.) * b[i - 3]) / (ri - 1.))
        else:
            b.append(2. * xnorm * b[i - 2] - b[i - 3])
    return b


def wf_gseval(sf: WfSurface, x: float, y: float) -> float:
    xb = _wf_basis(sf.type, x, sf.xorder, sf.xmaxmin, sf.xrange)
    yb = _wf_basis(sf.type, y, sf.yorder, sf.ymaxmin, sf.yrange)
    total = 0.0
    maxorder = max(sf.xorder + 1, sf.yorder + 1)
    xorder = sf.xorder
    ii = 0
    for i in range(1, sf.yorder + 1):
        accum = 0.0
        for k in range(xorder):
            accum = accum + sf.coeff[ii] * xb[k]
            ii += 1
        accum = accum * yb[i - 1]
        total = total + accum
        if sf.xterms == 0:
            xorder = 1
        elif sf.xterms == 2 and (i + sf.xorder + 1) > maxorder:
            xorder = xorder - 1
    return total


def wf_gsder(sf1: WfSurface | None, x: float, y: float, nxd: int, nyd: int) -> float:
    """wf_gsder: the derivative surface's coefficients, as IRAF scales them in
    a copy of sf1's."""
    if sf1 is None:
        return 0.0
    if nxd == 0 and nyd == 0:
        return wf_gseval(sf1, x, y)
    nxder = min(nxd, sf1.xorder - 1)
    nyder = min(nyd, sf1.yorder - 1)
    xterms = sf1.xterms
    if xterms == 0:
        if nxder > 0 and nyder > 0:
            xo2, yo2, nc2 = 1, 1, 1
        elif nxder > 0:
            xo2, yo2 = max(1, sf1.xorder - nxder), 1
            nc2 = xo2
        elif nyder > 0:
            xo2, yo2 = 1, max(1, sf1.yorder - nyder)
            nc2 = yo2
        else:
            xo2, yo2, nc2 = 1, 1, 1
    elif xterms == 2:
        maxorder1 = max(sf1.xorder + 1, sf1.yorder + 1)
        xo2 = max(1, min(maxorder1 - 1 - nyder - nxder, sf1.xorder - nxder))
        yo2 = max(1, min(maxorder1 - 1 - nyder - nxder, sf1.yorder - nyder))
        order = min(xo2, yo2)
        nc2 = xo2 * yo2 - order * (order - 1) // 2
    else:
        xo2 = max(1, sf1.xorder - nxder)
        yo2 = max(1, sf1.yorder - nyder)
        nc2 = xo2 * yo2
    c = list(sf1.coeff)
    c2 = [0.0] * nc2
    if xterms == 1:
        p2 = (yo2 - 1) * xo2
        p1 = (sf1.yorder - 1) * sf1.xorder
        for i in range(sf1.yorder, nyder, -1):
            for j in range(i, i - nyder, -1):
                for k in range(xo2):
                    c[p1 + nxder + k] = c[p1 + nxder + k] * float(j - 1)
            for j in range(sf1.xorder, nxder, -1):
                for k in range(j, j - nxder, -1):
                    c[p1 + j - 1] = c[p1 + j - 1] * (k - 1)
            c2[p2:p2 + xo2] = c[p1 + nxder:p1 + nxder + xo2]
            p2 -= xo2
            p1 -= sf1.xorder
    elif xterms == 2:
        maxorder1 = max(sf1.xorder + 1, sf1.yorder + 1)
        maxorder2 = max(xo2 + 1, yo2 + 1)
        p2 = nc2
        p1 = sf1.ncoeff
        for i in range(sf1.yorder, nyder, -1):
            nmove1 = max(0, min(maxorder1 - i, sf1.xorder))
            nmove2 = max(0, min(maxorder2 - i + nyder, xo2))
            p1 -= nmove1
            p2 -= nmove2
            for j in range(i, i - nyder, -1):
                for k in range(nmove2):
                    c[p1 + nxder + k] = c[p1 + nxder + k] * float(j - 1)
            for j in range(nmove1, nxder, -1):
                for k in range(j, j - nxder, -1):
                    c[p1 + j - 1] = c[p1 + j - 1] * (k - 1)
            c2[p2:p2 + nmove2] = c[p1 + nxder:p1 + nxder + nmove2]
    else:
        if nxder > 0 and nyder > 0:
            c2[0] = 0.0
        elif nxder > 0:
            p2 = nc2 - 1
            for j in range(sf1.xorder, nxder, -1):
                for k in range(j, j - nxder, -1):
                    c[j - 1] = c[j - 1] * (k - 1)
                c2[p2] = c[j - 1]
                p2 -= 1
        elif nyder > 0:
            p1 = sf1.ncoeff - 1
            for i in range(sf1.yorder, nyder, -1):
                for j in range(i, i - nyder, -1):
                    c[p1] = c[p1] * (j - 1)
                p1 -= 1
            c2[:] = c[p1 + 1:p1 + 1 + nc2]
    sf2 = WfSurface(sf1.type, xo2, yo2, xterms, nc2, sf1.xrange, sf1.xmaxmin,
                    sf1.yrange, sf1.ymaxmin, c2)
    zfit = wf_gseval(sf2, x, y)
    if sf2.type != 3:
        zfit = sf2.xrange ** nxder * sf2.yrange ** nyder * zfit
    return zfit


def _tnx_attr(fc: Call, name: str):
    """mw_gwattrs on axis FC_IRA, then FC_IDEC: IRAF passes the index within the
    call (1 or 2) as the axis number."""
    for i in (fc.data["ira"], fc.data["idec"]):
        v = fc.wcs.gwattrs(i + 1, name)
        if v is not None:
            return v
    return None


def _init_tnx(fc: Call) -> None:
    """wf_tnx_init."""
    from . import iraffmt

    fc.data["ira"], fc.data["idec"] = ira, idec = _decaxis(fc)
    fc.data["w"] = w = _w(fc)
    dec = (90.0 - w[idec]) / DRADIAN
    v = _tnx_attr(fc, "longpole")
    longp = None if v is None else iraffmt.ctod(v)
    if longp is None:
        longp = 180.0
    fc.data["longp"] = longp / DRADIAN
    fc.data["colatp"] = dec
    fc.data["coslatp"] = math.cos(dec)
    fc.data["sinlatp"] = math.sin(dec)
    v = _tnx_attr(fc, "ro")
    ro = None if v is None else iraffmt.ctod(v)
    fc.data["rodeg"] = 180.0 / DPI if ro is None else ro
    v = fc.wcs.gwattrs(ira + 1, "lngcor")
    fc.data["lngcor"] = None if v is None else wf_gsopen(v)
    v = fc.wcs.gwattrs(idec + 1, "latcor")
    fc.data["latcor"] = None if v is None else wf_gsopen(v)
    fc.data["sphtol"] = 1.0e-5


def _tnx_fwd(fc: Call, p: list) -> list:
    d = fc.data
    ira, idec = d["ira"], d["idec"]
    x = p[ira] if d["lngcor"] is None else p[ira] + wf_gseval(d["lngcor"], p[ira], p[idec])
    y = p[idec] if d["latcor"] is None else p[idec] + wf_gseval(d["latcor"], p[ira], p[idec])
    r = math.sqrt(x * x + y * y)
    phi = 0.0 if r == 0.0 else math.atan2(x, -y)
    theta = math.atan2(d["rodeg"], r)
    costhe = math.cos(theta)
    sinthe = math.sin(theta)
    dphi = phi - d["longp"]
    cosphi = math.cos(dphi)
    sinphi = math.sin(dphi)
    x = sinthe * d["sinlatp"] - costhe * d["coslatp"] * cosphi
    if abs(x) < d["sphtol"]:
        x = -math.cos(theta + d["colatp"]) + costhe * d["coslatp"] * (1.0 - cosphi)
    y = -costhe * sinphi
    dlng = math.atan2(y, x) if (x != 0.0 or y != 0.0) else dphi + DPI
    wra = d["w"][ira]
    ra = wra + dlng * DRADIAN
    if wra >= 0.0:
        if ra < 0.0:
            ra = ra + 360.0
    elif ra > 0.0:
        ra = ra - 360.0
    if ra > 360.0:
        ra = ra - 360.0
    elif ra < -360.0:
        ra = ra + 360.0
    if _dmod(dphi, DPI) == 0.0:
        dec = (theta + cosphi * d["colatp"]) * DRADIAN
        if dec > 90.0:
            dec = 180.0 - dec
        if dec < -90.0:
            dec = -180.0 - dec
    else:
        z = sinthe * d["coslatp"] + costhe * d["sinlatp"] * cosphi
        if abs(z) > 0.99:
            a = math.acos(math.sqrt(x * x + y * y))
            dec = (a if z >= 0.0 else -a) * DRADIAN
        else:
            dec = math.asin(z) * DRADIAN
    w = [0.0, 0.0]
    w[ira] = ra
    w[idec] = dec
    return w


def _tnx_inv(fc: Call, w: list) -> list:
    d = fc.data
    ira, idec = d["ira"], d["idec"]
    ra = (w[ira] - d["w"][ira]) / DRADIAN
    dec = w[idec] / DRADIAN
    cosra, sinra = math.cos(ra), math.sin(ra)
    cosdec, sindec = math.cos(dec), math.sin(dec)
    x = sindec * d["sinlatp"] - cosdec * d["coslatp"] * cosra
    if abs(x) < d["sphtol"]:
        x = -math.cos(dec + d["colatp"]) + cosdec * d["coslatp"] * (1.0 - cosra)
    y = -cosdec * sinra
    dphi = math.atan2(y, x) if (x != 0.0 or y != 0.0) else ra - DPI
    phi = d["longp"] + dphi
    if phi > DPI:
        phi = phi - DTWOPI
    elif phi < -DPI:
        phi = phi + DTWOPI
    if _dmod(ra, DPI) == 0.0:
        theta = dec + cosra * d["colatp"]
        if theta > DHALFPI:
            theta = DPI - theta
        if theta < -DHALFPI:
            theta = -DPI - theta
    else:
        z = sindec * d["coslatp"] + cosdec * d["sinlatp"] * cosra
        if abs(z) > 0.99:
            a = math.acos(math.sqrt(x * x + y * y))
            theta = a if z >= 0.0 else -a
        else:
            theta = math.asin(z)
    s = math.sin(theta)
    p = [0.0, 0.0]
    if s == 0.0:
        p[ira] = p[idec] = None
        return p
    r = d["rodeg"] * math.cos(theta) / s
    lc, tc = d["lngcor"], d["latcor"]
    if lc is None and tc is None:
        p[ira] = r * math.sin(phi)
        p[idec] = -r * math.cos(phi)
        return p
    xm = r * math.sin(phi)
    ym = -r * math.cos(phi)
    x, y = xm, ym
    niter = 0
    dmax = 30. / 3600.
    while True:
        if lc is not None:
            f = x + wf_gseval(lc, x, y) - xm
            fx = 1.0 + wf_gsder(lc, x, y, 1, 0)
            fy = wf_gsder(lc, x, y, 0, 1)
        else:
            f, fx, fy = x - xm, 1.0, 0.0
        if tc is not None:
            g = y + wf_gseval(tc, x, y) - ym
            gx = wf_gsder(tc, x, y, 1, 0)
            gy = 1.0 + wf_gsder(tc, x, y, 0, 1)
        else:
            g, gx, gy = y - ym, 0.0, 1.0
        denom = fx * gy - fy * gx
        if denom == 0.0:
            break
        dx = (-f * gy + g * fy) / denom
        dy = (-g * fx + f * gx) / denom
        x = x + max(-dmax, min(dmax, dx))
        y = y + max(-dmax, min(dmax, dy))
        if max(abs(dx), abs(dy), abs(f), abs(g)) < 2.80e-7:
            break
        niter += 1
        if niter >= 20:
            break
    p[ira] = x
    p[idec] = y
    return p


DRIVERS = {
    "tan": (_init_zenithal, _tan_fwd, _tan_inv),
    "sin": (_init_zenithal, _sin_fwd, _sin_inv),
    "arc": (_init_zenithal, _arc_fwd, _arc_inv),
    "car": (_init_car, _car_fwd, _car_inv),
    "tnx": (_init_tnx, _tnx_fwd, _tnx_inv),
}


# --------------------------------------------------------------- mw_sctran


def _system(mw: Mwcs, name: str) -> System:
    """mw_ssystem: "world" is the default WCS; anything else by its name."""
    if name == "world":
        return mw.wcs
    for s in mw.systems:
        if s.name == name:
            return s
    raise MwcsError(f"WCS not found ({name})")


@dataclass
class CTran:
    ndim: int
    axis: list                      # 1-based physical axes
    type: int = LNR
    ltm: np.ndarray | None = None   # row form, naxes x naxes
    ltv: np.ndarray | None = None
    calls_in: list = field(default_factory=list)
    calls_out: list = field(default_factory=list)

    def _ltran(self, p):
        """mw_ltrand: ltv first, then the terms."""
        n = self.ndim
        out = []
        for j in range(n):
            v = self.ltv[j]
            for i in range(n):
                v = v + self.ltm[j, i] * p[i]
            out.append(float(v))
        return out

    def ctran(self, p1) -> list:
        """mw_ctrand."""
        n = self.ndim
        p1 = [float(v) for v in p1]
        if self.type == LNR:
            return [float(self.ltm[i, i] * p1[i] + self.ltv[i]) for i in range(n)]
        if self.type == LRO:
            return self._ltran(p1)
        iv = list(p1)
        for fc in self.calls_in:
            v1 = [p1[a] for a in fc.axes]
            v2 = DRIVERS[fc.name][2](fc, v1)
            for i, a in enumerate(fc.axes):
                iv[a] = v2[i]
        ov = self._ltran(iv)
        p2 = list(ov)
        for fc in self.calls_out:
            v1 = [ov[a] for a in fc.axes]
            v2 = DRIVERS[fc.name][1](fc, v1)
            for i, a in enumerate(fc.axes):
                p2[a] = v2[i]
        return p2

    def c2(self, x1: float, y1: float) -> tuple[float, float]:
        """mw_c2trand."""
        m, v = self.ltm, self.ltv
        if self.type == LNR:
            return float(m[0, 0] * x1 + v[0]), float(m[1, 1] * y1 + v[1])
        if self.type == LRO:
            return (float(m[0, 0] * x1 + m[0, 1] * y1 + v[0]),
                    float(m[1, 0] * x1 + m[1, 1] * y1 + v[1]))
        x2, y2 = self.ctran([x1, y1])
        return x2, y2

    def c1(self, x1: float) -> float:
        """mw_c1trand."""
        if self.type == LNR:
            return float(self.ltm[0, 0] * x1 + self.ltv[0])
        return self.ctran([x1])[0]


def _calls(ct: CTran, wcs: System, forward: bool) -> list:
    calls = []
    for i, ax in enumerate(ct.axis):
        fno = wcs.axclass.get(ax, 0)
        if fno == 0:
            continue
        if any(i in fc.axes for fc in calls):
            continue
        name, faxes = wcs.funcs[fno - 1]
        if name not in DRIVERS:
            raise MwcsError(f"WCS function {name} is not supported")
        axes = []
        for a in faxes:
            if a not in ct.axis:
                raise MwcsError("Missing axis")
            axes.append(ct.axis.index(a))
        fc = Call(ct, wcs, name, axes, forward)
        DRIVERS[name][0](fc)
        calls.append(fc)
    return calls


def sctran(mw: Mwcs, system1: str, system2: str, axes: list[int]) -> CTran:
    """mw_sctran: axes are the 1-based physical axes of axbits."""
    w1 = _system(mw, system1)
    w2 = _system(mw, system2)
    naxes = len(axes)
    ct = CTran(naxes, list(axes))
    pdim = min(w1.ndim, w2.ndim, mw.ndim)
    ct.calls_in = _calls(ct, w1, False)
    i_ltm = np.eye(pdim) if w1.cd is None else invertd(w1.cd[:pdim, :pdim])
    if w1.w is not None:
        i_ltv = np.array(w1.w[:pdim], dtype=float)
        for fc in ct.calls_in:
            for a in fc.axes:
                i_ltv[ct.axis[a] - 1] = 0.0
        t_ltv = _vmul(i_ltm, i_ltv)
        i_ltv = -t_ltv if w1.r is None else np.asarray(w1.r[:pdim]) - t_ltv
    else:
        i_ltv = np.zeros(pdim) if w1.r is None else np.array(w1.r[:pdim], dtype=float)
    ct.calls_out = _calls(ct, w2, True)
    o_ltm = np.eye(pdim) if w2.cd is None else np.array(w2.cd[:pdim, :pdim], dtype=float)
    t_ltv = np.zeros(pdim) if w2.r is None else np.asarray(w2.r[:pdim]) * -1.0
    o_ltv = _vmul(o_ltm, t_ltv)
    if w2.w is not None:
        t_ltv = np.array(w2.w[:pdim], dtype=float)
        o_ltv = t_ltv + o_ltv
        for fc in ct.calls_out:
            for a in fc.axes:
                k = ct.axis[a] - 1
                o_ltv[k] = o_ltv[k] - t_ltv[k]
    t_ltm = _mmul(o_ltm, i_ltm)
    t_ltv = _vmul(o_ltm, i_ltv)
    t_ltv = o_ltv + t_ltv
    ltm = np.zeros((naxes, naxes))
    ltv = np.zeros(naxes)
    for i in range(naxes):
        row = t_ltm[axes[i] - 1]
        for j in range(pdim):
            if (j + 1) not in axes:
                if abs(row[j]) > EPSILOND * 100.0:
                    raise MwcsError("rotated axes are dependent")
            else:
                ltm[i, axes.index(j + 1)] = row[j]
        ltv[i] = t_ltv[axes[i] - 1]
    ct.ltm, ct.ltv = ltm, ltv
    if ct.calls_in or ct.calls_out:
        ct.type = GEN
    else:
        ct.type = LNR
        for j in range(naxes):
            for i in range(naxes):
                if i != j and abs(ltm[j, i]) > EPSILOND * 100.0:
                    ct.type = LRO
    return ct
