"""The SLALIB routines IRAF's sky coordinate library (pkg/xtools/skywcs) calls,
from IRAF's copy in math/slalib (P. T. Wallace's SLALIB, Fortran), in double
precision and in the Fortran's order of operations, so the results are IRAF's
to the last bit.

Matrices are 3x3 nested lists with m[i][j] the Fortran M(I+1, J+1).
IRAF compiles SLALIB with f2c: MOD is libf2c's d_mod (x - y*trunc(x/y), not
the exact remainder), and REAL arithmetic is single precision with the
intrinsics computed in double and rounded.

The names keep IRAF's (slPRCS is sla_PRECES with an integer system, 1 for FK4
and 2 for FK5).

SLALIB is Copyright (C) P. T. Wallace and CCLRC; IRAF distributes it under the
terms in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math

import numpy as _np

DPI = 3.141592653589793238462643
D2PI = 6.283185307179586476925287
AS2R = 0.484813681109535994e-5


# ----------------------------------------------------------------- f2c


def dmod(x: float, y: float) -> float:
    """libf2c's d_mod, as IRAF builds it: x - y * trunc(x / y), the product
    rounded before the difference -- not the exact fmod."""
    q = x / y
    q = math.floor(q) if q >= 0 else -math.floor(-q)
    return x - y * q


def dsign(a: float, b: float) -> float:
    """libf2c's d_sign: |a| with b's sign, +|a| for b = -0."""
    return abs(a) if b >= 0 else -abs(a)


# ----------------------------------------------------------------- vectors


def ds2c(a: float, b: float) -> list:
    """slDS2C."""
    cosb = math.cos(b)
    return [math.cos(a) * cosb, math.sin(a) * cosb, math.sin(b)]


def dc2s(v) -> tuple[float, float]:
    """slDC2S."""
    x, y, z = v[0], v[1], v[2]
    r = math.sqrt(x * x + y * y)
    a = 0.0 if r == 0.0 else math.atan2(y, x)
    b = 0.0 if z == 0.0 else math.atan2(z, r)
    return a, b


def da2p(angle: float) -> float:
    """slDA2P: 0 to 2pi."""
    w = dmod(angle, 6.283185307179586476925286766559)
    if w < 0.0:
        w = w + 6.283185307179586476925286766559
    return w


def dtps(xi: float, eta: float, raz: float, decz: float):
    """slDTPS: tangent-plane (xi, eta) about (raz, decz) to (ra, dec)."""
    sdecz = math.sin(decz)
    cdecz = math.cos(decz)
    denom = cdecz - eta * sdecz
    ra = da2p(math.atan2(xi, denom) + raz)
    dec = math.atan2(sdecz + eta * cdecz, math.sqrt(xi * xi + denom * denom))
    return ra, dec


def da1p(angle: float) -> float:
    """slDA1P: -pi to pi."""
    w = dmod(angle, D2PI)
    if abs(w) >= DPI:
        w = w - dsign(D2PI, angle)
    return w


def dmxv(m, va) -> list:
    """slDMXV: m . va."""
    out = []
    for j in range(3):
        w = 0.0
        for i in range(3):
            w = w + m[j][i] * va[i]
        out.append(w)
    return out


def dimxv(m, va) -> list:
    """slDIMV: transpose(m) . va."""
    out = []
    for j in range(3):
        w = 0.0
        for i in range(3):
            w = w + m[i][j] * va[i]
        out.append(w)
    return out


def dmxm(a, b) -> list:
    """slDMXM."""
    c = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            w = 0.0
            for k in range(3):
                w = w + a[i][k] * b[k][j]
            c[i][j] = w
    return c


def dvdv(va, vb) -> float:
    """slDVDV."""
    return va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2]


def dvn(v):
    """slDVN: (unit vector, modulus)."""
    w1 = 0.0
    for i in range(3):
        w2 = v[i]
        w1 = w1 + w2 * w2
    w1 = math.sqrt(w1)
    vm = w1
    if w1 <= 0.0:
        w1 = 1.0
    return [v[i] / w1 for i in range(3)], vm


def dvxv(va, vb) -> list:
    """slDVXV."""
    return [va[1] * vb[2] - va[2] * vb[1], va[2] * vb[0] - va[0] * vb[2],
            va[0] * vb[1] - va[1] * vb[0]]


def dav2m(axvec) -> list:
    """slDAVM: rotation matrix from an axial vector."""
    x, y, z = axvec
    phi = math.sqrt(x * x + y * y + z * z)
    s = math.sin(phi)
    c = math.cos(phi)
    w = 1.0 - c
    if phi != 0.0:
        x = x / phi
        y = y / phi
        z = z / phi
    return [[x * x * w + c, x * y * w + z * s, x * z * w - y * s],
            [x * y * w - z * s, y * y * w + c, y * z * w + x * s],
            [x * z * w + y * s, y * z * w - x * s, z * z * w + c]]


def dc62s(v):
    """slDC6S: (a, b, r, ad, bd, rd)."""
    x, y, z, xd, yd, zd = v
    rxy2 = x * x + y * y
    r2 = rxy2 + z * z
    if r2 == 0.0:
        x, y, z = xd, yd, zd
        rxy2 = x * x + y * y
        r2 = rxy2 + z * z
    rxy = math.sqrt(rxy2)
    xyp = x * xd + y * yd
    if rxy2 != 0.0:
        a = math.atan2(y, x)
        b = math.atan2(z, rxy)
        ad = (x * yd - y * xd) / rxy2
        bd = (zd * rxy2 - z * xyp) / (r2 * rxy)
    else:
        a = 0.0
        b = math.atan2(z, rxy) if z != 0.0 else 0.0
        ad = bd = 0.0
    r = math.sqrt(r2)
    rd = (xyp + z * zd) / r if r != 0.0 else 0.0
    return a, b, r, ad, bd, rd


def deuler(order: str, phi: float, theta: float, psi: float) -> list:
    """slDEUL."""
    result = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    n_axes = len(order)
    for n in range(3):
        if n >= n_axes:
            continue
        rotn = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
        angle = (phi, theta, psi)[n]
        s = math.sin(angle)
        c = math.cos(angle)
        axis = order[n]
        if axis in "Xx1":
            rotn[1][1] = c
            rotn[1][2] = s
            rotn[2][1] = -s
            rotn[2][2] = c
        elif axis in "Yy2":
            rotn[0][0] = c
            rotn[0][2] = -s
            rotn[2][0] = s
            rotn[2][2] = c
        elif axis in "Zz3":
            rotn[0][0] = c
            rotn[0][1] = s
            rotn[1][0] = -s
            rotn[1][1] = c
        else:
            n_axes = 0
        wm = [[0.0] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                w = 0.0
                for k in range(3):
                    w = w + rotn[i][k] * result[k][j]
                wm[i][j] = w
        result = wm
    return result


# ----------------------------------------------------------------- time


def caldj(iy: int, im: int, iday: int):
    """slCADJ: (mjd, status)."""
    if 0 <= iy <= 49:
        ny = iy + 2000
    elif 50 <= iy <= 99:
        ny = iy + 1900
    else:
        ny = iy
    return cldj(ny, im, iday)


def _fdiv(a: int, b: int) -> int:
    """Fortran integer division: truncation toward zero."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def _fmod(a: int, b: int) -> int:
    return a - _fdiv(a, b) * b


def cldj(iy: int, im: int, iday: int):
    """slCLDJ: (mjd, status)."""
    mtab = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    djm = 0.0
    if iy < -4699:
        return djm, 1
    if not 1 <= im <= 12:
        return djm, 2
    j = 0
    mtab[1] = 29 if _fmod(iy, 4) == 0 else 28
    if _fmod(iy, 100) == 0 and _fmod(iy, 400) != 0:
        mtab[1] = 28
    if iday < 1 or iday > mtab[im - 1]:
        j = 3
    djm = float(_fdiv(1461 * (iy - _fdiv(12 - im, 10) + 4712), 4)
                + _fdiv(306 * _fmod(im + 9, 12) + 5, 10)
                - _fdiv(3 * _fdiv(iy - _fdiv(12 - im, 10) + 4900, 100), 4)
                + iday - 2399904)
    return djm, j


def epb(date: float) -> float:
    """slEPB: MJD to Besselian epoch."""
    return 1900.0 + (date - 15019.81352) / 365.242198781


def epb2d(e: float) -> float:
    """slEB2D."""
    return 15019.81352 + (e - 1900.0) * 365.242198781


def epj(date: float) -> float:
    """slEPJ: MJD to Julian epoch."""
    return 2000.0 + (date - 51544.5) / 365.25


def epj2d(e: float) -> float:
    """slEJ2D."""
    return 51544.5 + (e - 2000.0) * 365.25


# ----------------------------------------------------------------- precession


def prec(ep0: float, ep1: float) -> list:
    """slPREC: IAU 1976 precession matrix."""
    t0 = (ep0 - 2000.0) / 100.0
    t = (ep1 - ep0) / 100.0
    tas2r = t * AS2R
    w = 2306.2181 + (1.39656 - 0.000139 * t0) * t0
    zeta = (w + ((0.30188 - 0.000344 * t0) + 0.017998 * t) * t) * tas2r
    z = (w + ((1.09468 + 0.000066 * t0) + 0.018203 * t) * t) * tas2r
    theta = ((2004.3109 + (-0.85330 - 0.000217 * t0) * t0)
             + ((-0.42665 - 0.000217 * t0) - 0.041833 * t) * t) * tas2r
    return deuler("ZYZ", -zeta, theta, -z)


def prebn(bep0: float, bep1: float) -> list:
    """slPRBN: Newcomb's precession, Besselian epochs."""
    bigt = (bep0 - 1850.0) / 100.0
    t = (bep1 - bep0) / 100.0
    tas2r = t * AS2R
    w = 2303.5548 + (1.39720 + 0.000059 * bigt) * bigt
    zeta = (w + (0.30242 - 0.000269 * bigt + 0.017996 * t) * t) * tas2r
    z = (w + (1.09478 + 0.000387 * bigt + 0.018324 * t) * t) * tas2r
    theta = (2005.1125 + (-0.85294 - 0.000365 * bigt) * bigt
             + (-0.42647 - 0.000365 * bigt - 0.041802 * t) * t) * tas2r
    return deuler("ZYZ", -zeta, theta, -z)


def prcs(system: int, ep0: float, ep1: float, ra: float, dc: float):
    """slPRCS (IRAF's sla_PRECES): 1 FK4, 2 FK5; -99 for any other system."""
    if system not in (1, 2):
        return -99.0, -99.0
    pm = prebn(ep0, ep1) if system == 1 else prec(ep0, ep1)
    v2 = dmxv(pm, ds2c(ra, dc))
    ra, dc = dc2s(v2)
    return da2p(ra), dc


# ----------------------------------------------------------------- E-terms, FK4/FK5


def etrms(ep: float) -> list:
    """slETRM: the E-terms of aberration."""
    t = (ep - 1950.0) * 1.00002135903e-2
    e = 0.01673011 - (0.00004193 + 0.000000126 * t) * t
    e0 = (84404.836 - (46.8495 + (0.00319 + 0.00181 * t) * t) * t) * AS2R
    p = (1015489.951 + (6190.67 + (1.65 + 0.012 * t) * t) * t) * AS2R
    ek = e * 20.49552 * AS2R
    cp = math.cos(p)
    return [ek * math.sin(p), -ek * cp * math.cos(e0), -ek * cp * math.sin(e0)]


def addet(rm: float, dm: float, eq: float):
    """slADET: add the E-terms."""
    a = etrms(eq)
    v = ds2c(rm, dm)
    v = [v[i] + a[i] for i in range(3)]
    rc, dc = dc2s(v)
    return da2p(rc), dc


def subet(rc: float, dc: float, eq: float):
    """slSUET: remove the E-terms."""
    a = etrms(eq)
    v = ds2c(rc, dc)
    f = 1.0 + dvdv(v, a)
    v = [f * v[i] - a[i] for i in range(3)]
    rm, dm = dc2s(v)
    return da2p(rm), dm


_PMF = 100.0 * 60.0 * 60.0 * 360.0 / D2PI
_A = [-1.62557e-6, -0.31919e-6, -0.13843e-6, +1.245e-3, -1.580e-3, -0.659e-3]
# fk45z EM(I, J): EM[i][j], i = 0..5, j = 0..2
_EM45 = [[+0.9999256782, -0.0111820611, -0.0048579477],
         [+0.0111820610, +0.9999374784, -0.0000271765],
         [+0.0048579479, -0.0000271474, +0.9999881997],
         [-0.000551, -0.238565, +0.435739],
         [+0.238514, -0.002667, -0.008541],
         [-0.435623, +0.012254, +0.002117]]
_EMI = [[+0.9999256795, +0.0111814828, +0.0048590039, -0.00000242389840,
         -0.00000002710544, -0.00000001177742],
        [-0.0111814828, +0.9999374849, -0.0000271771, +0.00000002710544,
         -0.00000242392702, +0.00000000006585],
        [-0.0048590040, -0.0000271557, +0.9999881946, +0.00000001177742,
         +0.00000000006585, -0.00000242404995],
        [-0.000551, +0.238509, -0.435614, +0.99990432, +0.01118145, +0.00485852],
        [-0.238560, -0.002667, +0.012254, -0.01118145, +0.99991613, -0.00002717],
        [+0.435730, -0.008541, +0.002117, -0.00485852, -0.00002716, +0.99996684]]


def fk45z(r1950: float, d1950: float, bepoch: float):
    """slF45Z: FK4 B1950 (no proper motion) to FK5 J2000."""
    r0 = ds2c(r1950, d1950)
    w = (bepoch - 1950.0) / _PMF
    a1 = [_A[i] + w * _A[i + 3] for i in range(3)]
    w = r0[0] * a1[0] + r0[1] * a1[1] + r0[2] * a1[2]
    v1 = [r0[i] - a1[i] + w * r0[i] for i in range(3)]
    v2 = []
    for i in range(6):
        w = 0.0
        for j in range(3):
            w = w + _EM45[i][j] * v1[j]
        v2.append(w)
    w = (epj(epb2d(bepoch)) - 2000.0) / _PMF
    for i in range(3):
        v2[i] = v2[i] + w * v2[i + 3]
    w, d2000 = dc2s(v2)
    return da2p(w), d2000


def fk524(r2000, d2000, dr2000, dd2000, p2000, v2000):
    """slFK54: FK5 J2000 to FK4 B1950, with proper motion."""
    tiny = 1e-30
    vf = 21.095
    r, d = r2000, d2000
    ur = dr2000 * _PMF
    ud = dd2000 * _PMF
    px, rv = p2000, v2000
    sr, cr = math.sin(r), math.cos(r)
    sd, cd = math.sin(d), math.cos(d)
    x = cr * cd
    y = sr * cd
    z = sd
    w = vf * rv * px
    v1 = [x, y, z, -ur * y - cr * sd * ud + w * x, ur * x - sr * sd * ud + w * y,
          cd * ud + w * z]
    v2 = []
    for i in range(6):
        w = 0.0
        for j in range(6):
            w = w + _EMI[i][j] * v1[j]
        v2.append(w)
    x, y, z = v2[0], v2[1], v2[2]
    rxyz = math.sqrt(x * x + y * y + z * z)
    w = x * _A[0] + y * _A[1] + z * _A[2]
    x = x + _A[0] * rxyz - w * x
    y = y + _A[1] * rxyz - w * y
    z = z + _A[2] * rxyz - w * z
    rxyz = math.sqrt(x * x + y * y + z * z)
    x, y, z = v2[0], v2[1], v2[2]
    w = x * _A[0] + y * _A[1] + z * _A[2]
    wd = x * _A[3] + y * _A[4] + z * _A[5]
    x = x + _A[0] * rxyz - w * x
    y = y + _A[1] * rxyz - w * y
    z = z + _A[2] * rxyz - w * z
    xd = v2[3] + _A[3] * rxyz - wd * x
    yd = v2[4] + _A[4] * rxyz - wd * y
    zd = v2[5] + _A[5] * rxyz - wd * z
    rxysq = x * x + y * y
    rxy = math.sqrt(rxysq)
    if x == 0.0 and y == 0.0:
        r = 0.0
    else:
        r = math.atan2(y, x)
        if r < 0.0:
            r = r + D2PI
    d = math.atan2(z, rxy)
    if rxy > tiny:
        ur = (x * yd - y * xd) / rxysq
        ud = (zd * rxysq - z * (x * xd + y * yd)) / ((rxysq + z * z) * rxy)
    if px > tiny:
        rv = (x * xd + y * yd + z * zd) / (px * vf * rxyz)
        px = px / rxyz
    return r, d, ur / _PMF, ud / _PMF, px, rv


def pm(r0, d0, pr, pd, px, rv, ep0, ep1):
    """slPM: proper motion from ep0 to ep1."""
    vfr = (365.25 * 86400.0 / 149597870.0) * 4.8481368111e-6
    p = ds2c(r0, d0)
    w = vfr * rv * px
    em = [-pr * p[1] - pd * math.cos(r0) * math.sin(d0) + w * p[0],
          pr * p[0] - pd * math.sin(r0) * math.sin(d0) + w * p[1],
          pd * math.cos(d0) + w * p[2]]
    t = ep1 - ep0
    p = [p[i] + t * em[i] for i in range(3)]
    r1, d1 = dc2s(p)
    return da2p(r1), d1


def fk54z(r2000: float, d2000: float, bepoch: float):
    """slF54Z: (r1950, d1950, dr1950, dd1950)."""
    r, d, dr1950, dd1950, px, rv = fk524(r2000, d2000, 0.0, 0.0, 0.0, 0.0)
    r1950, d1950 = pm(r, d, dr1950, dd1950, 0.0, 0.0, 1950.0, bepoch)
    return r1950, d1950, dr1950, dd1950


_EPS = (-19.9e-3 * AS2R, -9.1e-3 * AS2R, +22.9e-3 * AS2R)
_OM = (-0.30e-3 * AS2R, +0.60e-3 * AS2R, +0.70e-3 * AS2R)


def fk5hz(r5: float, d5: float, epoch: float):
    """slF5HZ: FK5 J2000 to Hipparcos (ICRS), zero proper motion."""
    p5e = ds2c(r5, d5)
    r5h = dav2m(list(_EPS))
    t = 2000.0 - epoch
    rst = dav2m([_OM[0] * t, _OM[1] * t, _OM[2] * t])
    p5 = dimxv(rst, p5e)
    ph = dmxv(r5h, p5)
    w, dh = dc2s(ph)
    return da2p(w), dh


def hfk5z(rh: float, dh: float, epoch: float):
    """slHF5Z: Hipparcos (ICRS) to FK5 J2000: (r5, d5, dr5, dd5)."""
    ph = ds2c(rh, dh)
    r5h = dav2m(list(_EPS))
    sh = dmxv(r5h, list(_OM))
    t = epoch - 2000.0
    rst = dav2m([_OM[0] * t, _OM[1] * t, _OM[2] * t])
    r5ht = dmxm(r5h, rst)
    pv5e = dimxv(r5ht, ph)
    vv = dvxv(sh, ph)
    pv5e += dimxv(r5ht, vv)
    w, d5, _r, dr5, dd5, _v = dc62s(pv5e)
    return da2p(w), d5, dr5, dd5


# ----------------------------------------------------------------- galactic, ecliptic

_GAL = [[-0.054875539726, -0.873437108010, -0.483834985808],
        [+0.494109453312, -0.444829589425, +0.746982251810],
        [-0.867666135858, -0.198076386122, +0.455983795705]]
_SUP = [[-0.735742574804, +0.677261296414, +0.000000000000],
        [-0.074553778365, -0.080991471307, +0.993922590400],
        [+0.673145302109, +0.731271165817, +0.110081262225]]


def eqgal(dr: float, dd: float):
    """slEQGA: J2000 FK5 to IAU 1958 galactic."""
    v2 = dmxv(_GAL, ds2c(dr, dd))
    dl, db = dc2s(v2)
    return da2p(dl), da1p(db)


def galeq(dl: float, db: float):
    """slGAEQ."""
    v2 = dimxv(_GAL, ds2c(dl, db))
    dr, dd = dc2s(v2)
    return da2p(dr), da1p(dd)


def galsup(dl: float, db: float):
    """slGASU: galactic to de Vaucouleurs supergalactic."""
    v2 = dmxv(_SUP, ds2c(dl, db))
    dsl, dsb = dc2s(v2)
    return da2p(dsl), da1p(dsb)


def supgal(dsl: float, dsb: float):
    """slSUGA."""
    v2 = dimxv(_SUP, ds2c(dsl, dsb))
    dl, db = dc2s(v2)
    return da2p(dl), da1p(db)


def ecmat(date: float) -> list:
    """slECMA: equatorial to ecliptic rotation, mean of date."""
    t = (date - 51544.5) / 36525.0
    eps0 = AS2R * (84381.448 + (-46.8150 + (-0.00059 + 0.001813 * t) * t) * t)
    return deuler("X", eps0, 0.0, 0.0)


def eqecl(dr: float, dd: float, date: float):
    """slEQEC: J2000 FK5 to ecliptic of date."""
    v1 = ds2c(dr, dd)
    v2 = dmxv(prec(2000.0, epj(date)), v1)
    v1 = dmxv(ecmat(date), v2)
    dl, db = dc2s(v1)
    return da2p(dl), da1p(db)


def ecleq(dl: float, db: float, date: float):
    """slECEQ: ecliptic of date to J2000 FK5."""
    v1 = ds2c(dl, db)
    v2 = dimxv(ecmat(date), v1)
    v1 = dimxv(prec(2000.0, epj(date)), v2)
    dr, dd = dc2s(v1)
    return da2p(dr), da1p(dd)


# ----------------------------------------------------------------- apparent place
#
# Written from f2c's translation of the Fortran (IRAF's own f2c.e), since that is
# what IRAF compiles: f2c folds the constants (the literals below are its) and
# reorders some sums; in slEVP the REAL arithmetic is single precision, the
# intrinsics double, and a REAL times a double is a double -- _f marks every
# rounding to single.


def _f(x: float) -> float:
    return float(_np.float32(x))


def _rmod(x: float, y: float) -> float:
    """libf2c's r_mod, computed in double (the caller rounds to single)."""
    q = x / y
    q = math.floor(q) if q >= 0 else -math.floor(-q)
    return x - y * q


def nutc(date: float):
    """slNUTC: (dpsi, deps, eps0)."""
    from ._slalib_nutc import EPS, NA, PSI

    c_b2 = 1296000.0
    a2r = 4.848136811095359935899141e-6
    t = (date - 51544.5) / 36525.
    el = dmod(t * (t * (t * (t * -2.447e-4 + .051635) + 31.8792) + 1717915923.2178),
              c_b2) * a2r + 2.3555557434938792
    elp = dmod(t * (t * (t * (t * -1.149e-5 + 1.36e-4) - .5532) + 129596581.0481),
               c_b2) * a2r + 6.2400601269132832
    f = dmod(t * (t * (t * (t * 4.17e-6 - .001037) - 12.7512) + 1739527262.8478),
             c_b2) * a2r + 1.6279050815375191
    d = dmod(t * (t * (t * (t * -3.169e-5 + .006539) - 6.3706) + 1602961601.209),
             c_b2) * a2r + 5.1984665886601995
    om = dmod(t * (t * (t * (t * -5.939e-5 + .007702) + 7.4722) - 6962890.5431),
              c_b2) * a2r + 2.1824391966156709
    ve = dmod(t * 210664136.433548, c_b2) * a2r + 3.1761466969560757
    ma = dmod(t * 68905077.493988, c_b2) * a2r + 6.2034761129106224
    ju = dmod(t * 10925660.377991, c_b2) * a2r + .59954710507353404
    sa = dmod(t * 4399609.855732, c_b2) * a2r + .87401628401906706
    dp = math.sin(elp) * -153.1 - math.sin(elp * 2.) * 1.9
    de = 0.
    args = (el, elp, f, d, om, ve, ma, ju, sa)
    for j in range(len(NA) - 1, -1, -1):
        na = NA[j]
        theta = float(na[0]) * args[0]
        for k in range(1, 9):
            theta = theta + float(na[k]) * args[k]
        c = math.cos(theta)
        s = math.sin(theta)
        psi, eps = PSI[j], EPS[j]
        dp = dp + (psi[0] + psi[2] * t) * c + (psi[1] + psi[3] * t) * s
        de = de + (eps[0] + eps[2] * t) * c + (eps[1] + eps[3] * t) * s
    dpsi = (dp * 1e-6 - .042888 - t * .29856) * a2r
    deps = (de * 1e-6 - .005171 - t * .02408) * a2r
    eps0 = (((((t * -2.5e-8 - 5.1e-7) * t + .0019989) * t - 1.52e-4) * t
             - 46.80927) * t + 84381.412) * a2r
    return dpsi, deps, eps0


def nut(date: float) -> list:
    """slNUT: the nutation matrix."""
    dpsi, deps, eps0 = nutc(date)
    return deuler("XZX", eps0, -dpsi, -(eps0 + deps))


def prenut(epoch: float, date: float) -> list:
    """slPRNU: precession then nutation."""
    rmatp = prec(epoch, epj(date))
    return dmxm(nut(date), rmatp)


_F = None


def _evp_tables():
    global _F
    if _F is None:
        def r(*vals):
            return [float(_np.float32(v)) for v in vals]
        _F = {
            "ccsec3": r("-7.75702e-8")[0],
            "ccsec": r("1.2896e-6", ".5550147", "2.076942", "3.10281e-5", "4.035027",
                       ".3525565", "9.12419e-6", ".9990265", "2.622706", "9.79324e-7",
                       "5.508259", "15.59103"),
            "ccsgd": r("1.990969e-7")[0], "cckm": r("3.12214e-5")[0],
            "ccmld": r("2.661699e-6")[0], "ccfdi": r("2.399485e-7")[0],
            "ccampm": r(".1097594", "2.896773e-7", ".05450474", "1.438491e-7",
                        "-.02223581", "5.083103e-8", ".01002548", "-2.291823e-8",
                        ".01148966", "5.658888e-8", ".008249439", "4.063015e-8"),
            "ccpamv": r("8.326827e-11", "1.843484e-11", "1.988712e-12", "1.881276e-12"),
            "ccpam": r(".004960906", ".002727436", "8.392311e-4", ".001556861"),
            "ccim": r(".08978749")[0],
            "ccsel": r(".01675104", "-4.179579e-5", "-1.260516e-7", ".2220221",
                       ".02809917", "1.852532e-5", "1.589963", ".03418075", "1.4302e-5",
                       "2.994089", ".02590824", "4.15584e-6", ".8155457", ".02486352",
                       "6.83684e-6", "1.735614", ".01763719", "6.37044e-6", "1.968564",
                       ".0152402", "-2.517152e-6", "1.282417", ".008703393", "2.289292e-5",
                       "2.28082", ".0191801", "4.48452e-6", ".04833473", "1.641773e-4",
                       "-4.6542e-7", ".05589232", "-3.455092e-4", "-7.38856e-7",
                       ".04634443", "-2.658234e-5", "7.757e-8", ".008997041",
                       "6.329728e-6", "-1.939256e-9", ".02284178", "-9.94159e-5",
                       "6.7874e-8", ".04350267", "-6.839749e-5", "-2.714956e-7",
                       ".01348204", "1.091504e-5", "6.90376e-7", ".0310657",
                       "-1.665665e-4", "-1.590188e-7"),
            "ccamps": r("-2.279594e-5", "1.407414e-5", "8.273188e-6", "1.340565e-5",
                        "-2.490817e-7", "-3.494537e-5", "2.860401e-7", "1.289448e-7",
                        "1.627237e-5", "-1.823138e-7", "6.593466e-7", "1.322572e-5",
                        "9.258695e-6", "-4.674248e-7", "-3.646275e-7", "1.140767e-5",
                        "-2.049792e-5", "-4.74793e-6", "-2.638763e-6", "-1.245408e-7",
                        "9.516893e-6", "-2.748894e-6", "-1.319381e-6", "-4.549908e-6",
                        "-1.864821e-7", "7.31099e-6", "-1.92471e-6", "-8.772849e-7",
                        "-3.334143e-6", "-1.745256e-7", "-2.603449e-6", "7.359472e-6",
                        "3.168357e-6", "1.119056e-6", "-1.655307e-7", "-3.228859e-6",
                        "1.308997e-7", "1.013137e-7", "2.403899e-6", "-3.736225e-7",
                        "3.442177e-7", "2.671323e-6", "1.832858e-6", "-2.394688e-7",
                        "-3.478444e-7", "8.702406e-6", "-8.421214e-6", "-1.372341e-6",
                        "-1.455234e-6", "-4.998479e-8", "-1.488378e-6", "-1.251789e-5",
                        "5.226868e-7", "-2.049301e-7", "0", "-8.043059e-6", "-2.9913e-6",
                        "1.473654e-7", "-3.154542e-7", "0", "3.699128e-6", "-3.316126e-6",
                        "2.901257e-7", "3.407826e-7", "0", "2.55012e-6", "-1.241123e-6",
                        "9.901116e-8", "2.210482e-7", "0", "-6.351059e-7", "2.34165e-6",
                        "1.061492e-6", "2.878231e-7", "0"),
            "cc2pi": r("6.283185")[0],
        }
    return _F


_DCFEL = [1.7400353, 628.33195099091, 5.2796e-6, 6.2565836, 628.30194572674, -2.618e-6,
          4.7199666, 8399.7091449254, -1.978e-5, .19636505, 8433.466291172, -5.6044e-5,
          4.1547339, 52.993466764997, 5.8845e-6, 4.6524223, 21.354275911213, 5.6797e-6,
          4.2620486, 7.5025342197656, 5.5317e-6, 1.4740694, 3.8377331909193, 5.6093e-6]
_DCEPS = [.4093198, -2.27111e-4, -2.860401e-8]
_DCARGS = [5.0974222, -786.04195454652, 3.9584962, -575.33848094674, 1.633807,
           -1150.6769618935, 2.5487111, -393.02097727326, 4.9255514, -588.49265665348,
           1.3363463, -550.76098609303, 1.6072053, -522.37501616674, 1.362948,
           -1179.0629318198, 5.5657014, -1097.7134971135, 5.0708205, -157.74000881978,
           3.9318944, 52.96346478, 4.8989497, 39.809289073258, 1.3097446,
           77.540959633708, 3.5147141, 79.618578146517, 3.5413158, -548.68336758022]
_DCARGM = [5.167983, 8328.6911095275, 5.491315, -7214.06328381, 5.959853, 15542.754389685]


def evp(date: float, deqx: float):
    """slEVP: (dvb, dpb, dvh, dph), the Earth's barycentric and heliocentric
    velocity (AU/s) and position (AU)."""
    T = _evp_tables()
    f = _f
    sin, cos = math.sin, math.cos
    c_b2 = 6.2831853071796
    c_b4 = T["cc2pi"]
    ccsec, ccsel, ccamps, ccampm = T["ccsec"], T["ccsel"], T["ccamps"], T["ccampm"]
    ccsgd = T["ccsgd"]
    dcsld = 1.990987e-7
    dc1mme = .99999696

    ideq = 1 if deqx > 0. else 0
    dt = (date - 15019.5) / 36525.
    t = f(dt)
    dtsq = dt * dt
    tsq = f(dtsq)
    forbel = [0.0] * 7
    dml = 0.0
    for k in range(1, 9):
        dlocal = dmod(_DCFEL[k * 3 - 3] + dt * _DCFEL[k * 3 - 2]
                      + dtsq * _DCFEL[k * 3 - 1], c_b2)
        if k == 1:
            dml = dlocal
        else:
            forbel[k - 2] = f(dlocal)
    deps = dmod(_DCEPS[0] + dt * _DCEPS[1] + dtsq * _DCEPS[2], c_b2)
    sorbel = [0.0] * 17
    for k in range(1, 18):
        r1 = f(f(ccsel[k * 3 - 3] + f(t * ccsel[k * 3 - 2])) + f(tsq * ccsel[k * 3 - 1]))
        sorbel[k - 1] = f(_rmod(r1, c_b4))
    sn = [0.0] * 4
    for k in range(1, 5):
        r1 = f(ccsec[k * 3 - 2] + f(t * ccsec[k * 3 - 1]))
        a = f(_rmod(r1, c_b4))
        sn[k - 1] = f(sin(a))
    pertl = f(f(f(f(ccsec[0] * sn[0]) + f(ccsec[3] * sn[1]))
                + f(f(ccsec[6] + f(t * T["ccsec3"])) * sn[2])) + f(ccsec[9] * sn[3]))
    pertld = pertr = pertrd = 0.0
    for k in range(1, 16):
        a = f(dmod(_DCARGS[(k << 1) - 2] + dt * _DCARGS[(k << 1) - 1], c_b2))
        cosa = f(cos(a))
        sina = f(sin(a))
        c = ccamps[k * 5 - 5:k * 5]
        pertl = f(f(pertl + f(c[0] * cosa)) + f(c[1] * sina))
        pertr = f(f(pertr + f(c[2] * cosa)) + f(c[3] * sina))
        if k < 11:
            pertld = f(pertld + f(f(f(c[1] * cosa) - f(c[0] * sina)) * c[4]))
            pertrd = f(pertrd + f(f(f(c[3] * cosa) - f(c[2] * sina)) * c[4]))
    e = sorbel[0]
    g = forbel[0]
    esq = f(e * e)
    dparam = 1. - esq
    param = f(dparam)
    twoe = f(e + e)
    twog = f(g + g)
    phi = f(twoe * (f(1. - f(esq * .125)) * sin(g) + f(e * .625) * sin(twog)
                    + f(esq * _f(".54166667")) * sin(f(g + twog))))
    ff = f(g + phi)
    sinf = f(sin(ff))
    cosf = f(cos(ff))
    dpsi = dparam / (f(e * cosf) + 1.)
    phid = f(f(twoe * ccsgd) * f(f(f(f(esq * 1.5) + 1.) * cosf)
                                 + f(e * f(1.25 - f(f(sinf * sinf) * .5)))))
    psid = f(f(f(ccsgd * e) * sinf) / math.sqrt(param))
    d1pdro = pertr + 1.
    drd = d1pdro * (psid + dpsi * pertrd)
    drld = d1pdro * dpsi * (dcsld + phid + pertld)
    dtl = dmod(dml + phi + pertl, c_b2)
    dsinls = sin(dtl)
    dcosls = cos(dtl)
    dxhd = drd * dcosls - drld * dsinls
    dyhd = drd * dsinls + drld * dcosls
    pertl = pertld = pertp = pertpd = 0.0
    for k in range(1, 4):
        a = f(dmod(_DCARGM[(k << 1) - 2] + dt * _DCARGM[(k << 1) - 1], c_b2))
        sina = f(sin(a))
        cosa = f(cos(a))
        c = ccampm[(k << 2) - 4:(k << 2)]
        pertl = f(pertl + f(c[0] * sina))
        pertld = f(pertld + f(c[1] * cosa))
        pertp = f(pertp + f(c[2] * cosa))
        pertpd = f(pertpd - f(c[3] * sina))
    tl = f(forbel[1] + pertl)
    sinlm = f(sin(tl))
    coslm = f(cos(tl))
    sigma = f(T["cckm"] / f(pertp + 1.))
    a = f(sigma * f(T["ccmld"] + pertld))
    b = f(sigma * pertpd)
    dxhd = dxhd + f(a * sinlm) + f(b * coslm)
    dyhd = dyhd - f(a * coslm) + f(b * sinlm)
    dzhd = -(f(sigma * T["ccfdi"]) * cos(forbel[2]))
    dxbd = dxhd * dc1mme
    dybd = dyhd * dc1mme
    dzbd = dzhd * dc1mme
    sinlp = [0.0] * 4
    coslp = [0.0] * 4
    ccpamv = T["ccpamv"]
    for k in range(1, 5):
        plon = forbel[k + 2]
        pomg = sorbel[k]
        pecc = sorbel[k + 8]
        r1 = f(plon + f(pecc * 2.) * sin(f(plon - pomg)))
        tl = f(_rmod(r1, c_b4))
        sinlp[k - 1] = f(sin(tl))
        coslp[k - 1] = f(cos(tl))
        dxbd += ccpamv[k - 1] * (sinlp[k - 1] + pecc * sin(pomg))
        dybd -= ccpamv[k - 1] * (coslp[k - 1] + pecc * cos(pomg))
        dzbd -= f(ccpamv[k - 1] * sorbel[k + 12]) * cos(f(plon - sorbel[k + 4]))
    dcosep = cos(deps)
    dsinep = sin(deps)
    dyahd = dcosep * dyhd - dsinep * dzhd
    dzahd = dsinep * dyhd + dcosep * dzhd
    dyabd = dcosep * dybd - dsinep * dzbd
    dzabd = dsinep * dybd + dcosep * dzbd
    dr = dpsi * d1pdro
    flatm = f(T["ccim"] * sin(forbel[2]))
    a = f(sigma * cos(flatm))
    dxh = dr * dcosls - f(a * coslm)
    dyh = dr * dsinls - f(a * sinlm)
    dzh = -(sigma * sin(flatm))
    dxb = dxh * dc1mme
    dyb = dyh * dc1mme
    dzb = dzh * dc1mme
    ccpam = T["ccpam"]
    for k in range(1, 5):
        flat = f(sorbel[k + 12] * sin(f(forbel[k + 2] - sorbel[k + 4])))
        a = f(ccpam[k - 1] * (1. - sorbel[k + 8] * cos(f(forbel[k + 2] - sorbel[k]))))
        b = f(a * cos(flat))
        dxb -= f(b * coslp[k - 1])
        dyb -= f(b * sinlp[k - 1])
        dzb -= a * sin(flat)
    dyah = dcosep * dyh - dsinep * dzh
    dzah = dsinep * dyh + dcosep * dzh
    dyab = dcosep * dyb - dsinep * dzb
    dzab = dsinep * dyb + dcosep * dzb
    depj = epj(date)
    deqcor = ((depj - 1949.9997904423) * 8.5e-4 + .035) * 7.272205216643e-5
    dvh = [dxhd - deqcor * dyahd, dyahd + deqcor * dxhd, dzahd]
    dvb = [dxbd - deqcor * dyabd, dyabd + deqcor * dxbd, dzabd]
    dph = [dxh - deqcor * dyah, dyah + deqcor * dxh, dzah]
    dpb = [dxb - deqcor * dyab, dyab + deqcor * dxb, dzab]
    if ideq != 0:
        dprema = prec(depj, deqx)
        dvh, dvb, dph, dpb = (dmxv(dprema, v) for v in (dvh, dvb, dph, dpb))
    return dvb, dpb, dvh, dph


def mappa(eq: float, date: float) -> list:
    """slMAPA: the 21 star-independent mean-to-apparent parameters, flat as in
    the Fortran (0-based here); amprms[12:21] is the matrix, column-major."""
    amprms = [0.0] * 21
    amprms[0] = epj(date) - eq
    ebd, amprms[1:4], _ehd, eh = evp(date, eq)
    amprms[4:7], e = dvn(eh)
    amprms[7] = 1.9741260000000001e-8 / e
    for i in range(3):
        amprms[i + 8] = ebd[i] * 499.004782
    _vn, vm = dvn(amprms[8:11])
    amprms[11] = math.sqrt(1. - vm * vm)
    m = prenut(eq, date)
    amprms[12:21] = [m[i][j] for j in range(3) for i in range(3)]
    return amprms


def _amprms_matrix(amprms) -> list:
    flat = amprms[12:21]
    return [[flat[j * 3 + i] for j in range(3)] for i in range(3)]


def mapqk(rm, dm, pr, pd, px, rv, amprms):
    """slMAPQ: mean to apparent with precomputed parameters."""
    pmt, gr2e, ab1 = amprms[0], amprms[7], amprms[11]
    eb, ehn, abv = amprms[1:4], amprms[4:7], amprms[8:11]
    q = ds2c(rm, dm)
    pxr = px * 4.84813681109535994e-6
    w = rv * .21094502 * pxr
    em = [-pr * q[1] - pd * math.cos(rm) * math.sin(dm) + w * q[0],
          pr * q[0] - pd * math.sin(rm) * math.sin(dm) + w * q[1],
          pd * math.cos(dm) + w * q[2]]
    p = [q[i] + pmt * em[i] - pxr * eb[i] for i in range(3)]
    pn, w = dvn(p)
    pde = dvdv(pn, ehn)
    pdep1 = pde + 1.
    w = gr2e / max(pdep1, 1e-5)
    p1 = [pn[i] + w * (ehn[i] - pde * pn[i]) for i in range(3)]
    p1dv = dvdv(p1, abv)
    w = p1dv / (ab1 + 1.) + 1.
    p2 = [ab1 * p1[i] + w * abv[i] for i in range(3)]
    p3 = dmxv(_amprms_matrix(amprms), p2)
    ra, da = dc2s(p3)
    return da2p(ra), da


def map_(rm, dm, pr, pd, px, rv, eq, date):
    """slMAP: mean (eq) to geocentric apparent at date."""
    return mapqk(rm, dm, pr, pd, px, rv, mappa(eq, date))


def ampqk(ra, da, amprms):
    """slAMPQ: apparent to mean with precomputed parameters."""
    gr2e, ab1 = amprms[7], amprms[11]
    ehn, abv = amprms[4:7], amprms[8:11]
    p3 = ds2c(ra, da)
    p2 = dimxv(_amprms_matrix(amprms), p3)
    ab1p1 = ab1 + 1.
    p1 = list(p2)
    for _ in range(2):
        p1dv = dvdv(p1, abv)
        p1dvp1 = p1dv + 1.
        w = p1dv / ab1p1 + 1.
        p1 = [(p1dvp1 * p2[i] - w * abv[i]) / ab1 for i in range(3)]
        p1, w = dvn(p1)
    p = list(p1)
    for _ in range(5):
        pde = dvdv(p, ehn)
        pdep1 = pde + 1.
        w = pdep1 - gr2e * pde
        p = [(pdep1 * p1[i] - gr2e * ehn[i]) / w for i in range(3)]
        p, w = dvn(p)
    rm, dm = dc2s(p)
    return da2p(rm), dm


def amp(ra, da, date, eq):
    """slAMP: geocentric apparent at date to mean (eq)."""
    return ampqk(ra, da, mappa(eq, date))
