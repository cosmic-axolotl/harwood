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

from .imwcs import Mwcs, MwcsError, System, _mmul, _vmul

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
DRIVERS = {
    "tan": (_init_zenithal, _tan_fwd, _tan_inv),
    "sin": (_init_zenithal, _sin_fwd, _sin_inv),
    "arc": (_init_zenithal, _arc_fwd, _arc_inv),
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
    i_ltm = np.eye(pdim) if w1.cd is None else np.linalg.inv(w1.cd[:pdim, :pdim])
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
