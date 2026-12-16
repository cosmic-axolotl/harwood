"""IRAF's HEALPix pixel routines (images/imcoords/src/healpix.x), for
hpctran: map row <-> longitude, latitude, nested or ring ordering.

The arithmetic is SPP's: math.h's PI, HALFPI, TWOPI and RADIAN, the literal
0.66666666667 and every 0.5, 1. and 3. are single-precision constants, so an
expression of integers and those (the longitudes of pix2ang, the half-row of
pix2ang_ring) is evaluated in single precision; with a double in it, in
double.
"""

from __future__ import annotations

import math

import numpy as np

f32 = np.float32
NS_MAX = 8192
TWOTHIRDS = float(f32(0.66666666667))
PI = f32(3.1415926535897932385)
TWOPI = float(f32(6.2831853071795864769))
HALFPI = f32(1.5707963267948966192)
RADIAN = float(f32(57.295779513082320877))


class HealpixError(ValueError):
    pass


def _tables():
    x2pix, y2pix = [0] * 129, [0] * 129
    for i in range(1, 129):
        j, k, ip = i - 1, 0, 1
        while j != 0:
            id_ = j % 2
            j //= 2
            k = ip * id_ + k
            ip *= 4
        x2pix[i], y2pix[i] = k, 2 * k
    pix2x, pix2y = [0] * 1025, [0] * 1025
    for kpix in range(1, 1025):
        jpix, ix, iy, ip = kpix - 1, 0, 0, 1
        while jpix != 0:
            id_ = jpix % 2
            jpix //= 2
            ix = id_ * ip + ix
            id_ = jpix % 2
            jpix //= 2
            iy = id_ * ip + iy
            ip *= 2
        pix2x[kpix], pix2y[kpix] = ix, iy
    return x2pix, y2pix, pix2x, pix2y


X2PIX, Y2PIX, PIX2X, PIX2Y = _tables()


def _wrap(phi: float) -> float:
    if phi >= TWOPI:
        phi -= TWOPI
    if phi < 0.0:
        phi += TWOPI
    return phi


def ang2pix_nest(nside: int, theta: float, phi: float) -> int:
    z = math.cos(theta)
    za = abs(z)
    phi = _wrap(phi)
    tt = phi / float(HALFPI)
    if za <= TWOTHIRDS:
        jp = int(NS_MAX * (0.5 + tt - z * 0.75))
        jm = int(NS_MAX * (0.5 + tt + z * 0.75))
        ifp, ifm = jp // NS_MAX, jm // NS_MAX
        if ifp == ifm:
            face = ifp % 4 + 4
        elif ifp < ifm:
            face = ifp % 4
        else:
            face = ifm % 4 + 8
        ix = jm % NS_MAX
        iy = NS_MAX - jp % NS_MAX - 1
    else:
        ntt = min(int(tt), 3)
        tp = tt - ntt
        tmp = math.sqrt(3.0 * (1.0 - za))
        jp = min(int(NS_MAX * tp * tmp), NS_MAX - 1)
        jm = min(int(NS_MAX * (1.0 - tp) * tmp), NS_MAX - 1)
        if z >= 0:
            face, ix, iy = ntt, NS_MAX - jm - 1, NS_MAX - jp - 1
        else:
            face, ix, iy = ntt + 8, jp, jm
    ipf = ((X2PIX[ix // 128 + 1] + Y2PIX[iy // 128 + 1]) * (128 * 128)
           + (X2PIX[ix % 128 + 1] + Y2PIX[iy % 128 + 1]))
    ipf //= (NS_MAX // nside) ** 2
    return ipf + face * nside ** 2


def ang2pix_ring(nside: int, theta: float, phi: float) -> int:
    z = math.cos(theta)
    za = abs(z)
    phi = _wrap(phi)
    tt = phi / float(HALFPI)
    nl4 = 4 * nside
    ncap = 2 * nside * (nside - 1)
    npix = 12 * nside * nside
    if za <= TWOTHIRDS:
        jp = int(nside * (0.5 + tt - z * 0.75))
        jm = int(nside * (0.5 + tt + z * 0.75))
        ir = nside + 1 + jp - jm
        kshift = 1 if ir % 2 == 0 else 0
        ip = (jp + jm - nside + kshift + 1) // 2 + 1
        if ip > nl4:
            ip -= nl4
        ipix1 = ncap + nl4 * (ir - 1) + ip
    else:
        tp = tt - int(tt)
        tmp = math.sqrt(3.0 * (1.0 - za))
        jp = int(nside * tp * tmp)
        jm = int(nside * (1.0 - tp) * tmp)
        ir = jp + jm + 1
        ip = int(tt * ir) + 1
        if ip > 4 * ir:
            ip -= 4 * ir
        ipix1 = 2 * ir * (ir - 1) + ip
        if z <= 0.0:
            ipix1 = npix - 2 * ir * (ir + 1) + ip
    return ipix1 - 1


_JRLL = [0, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4]
_JPLL = [0, 1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7]


def pix2ang_nest(nside: int, ipix: int):
    fn = float(f32(1.0) * f32(nside))
    fact1 = 1.0 / (3.0 * fn * fn)
    fact2 = 2.0 / (3.0 * fn)
    nl4 = 4 * nside
    npface = nside * nside
    face = ipix // npface + 1
    ipf = ipix % npface
    ip_low = ipf % 1024 + 1
    ip_trunc = ipf // 1024
    ip_med = ip_trunc % 1024 + 1
    ip_hi = ip_trunc // 1024 + 1
    ix = 1024 * PIX2X[ip_hi] + 32 * PIX2X[ip_med] + PIX2X[ip_low]
    iy = 1024 * PIX2Y[ip_hi] + 32 * PIX2Y[ip_med] + PIX2Y[ip_low]
    jrt, jpt = ix + iy, ix - iy
    jr = _JRLL[face] * nside - jrt - 1
    nr = nside
    z = (2 * nside - jr) * fact2
    kshift = int(math.fmod(jr - nside, 2))
    if jr < nside:
        nr = jr
        z = 1.0 - nr * nr * fact1
        kshift = 0
    elif jr > 3 * nside:
        nr = nl4 - jr
        z = -1.0 + nr * nr * fact1
        kshift = 0
    jp = int((_JPLL[face] * nr + jpt + 1 + kshift) / 2)
    if jp > nl4:
        jp -= nl4
    if jp < 1:
        jp += nl4
    theta = math.acos(z)
    phi = f32(f32(jp) - f32(kshift + 1) * f32(0.5)) * f32(HALFPI / f32(nr))
    return theta, float(phi)


def pix2ang_ring(nside: int, ipix: int):
    npix = 12 * nside * nside
    ipix1 = ipix + 1
    nl2, nl4 = 2 * nside, 4 * nside
    ncap = 2 * nside * (nside - 1)
    fact1 = float(f32(1.5) * f32(nside))
    fact2 = float(f32(f32(3.0) * f32(nside)) * f32(nside))

    def cap(ip):
        hip = f32(f32(ip) / f32(2.0))
        fihip = float(int(hip))
        return int(math.sqrt(float(hip) - math.sqrt(fihip))) + 1

    if ipix1 <= ncap:
        iring = cap(ipix1)
        iphi = ipix1 - 2 * iring * (iring - 1)
        theta = math.acos(1.0 - iring * iring / fact2)
        phi = f32(f32(iphi) - f32(0.5)) * PI / f32(f32(2.0) * f32(iring))
    elif ipix1 <= nl2 * (5 * nside + 1):
        ip = ipix1 - ncap - 1
        iring = ip // nl4 + nside
        iphi = ip % nl4 + 1
        fodd = float(f32(0.5) * f32(1 + (iring + nside) % 2))   # a double variable
        theta = math.acos((nl2 - iring) / fact1)
        phi = (iphi - fodd) * float(PI) / float(f32(2.0) * f32(nside))
    else:
        ip = npix - ipix1 + 1
        iring = cap(ip)
        iphi = int(f32(f32(f32(4.0) * f32(iring)) + f32(1))
                   - f32(f32(ip) - f32(f32(f32(2.0) * f32(iring)) * f32(iring - 1))))
        theta = math.acos(-1.0 + iring * iring / fact2)
        phi = f32(f32(iphi) - f32(0.5)) * PI / f32(f32(2.0) * f32(iring))
    return theta, float(phi)


def ang2row(lng: float, lat: float, nest: bool, nside: int) -> int:
    if nside < 1 or nside > NS_MAX:
        raise HealpixError("nside out of range")
    if lat < -90.0 or lat > 90.0:
        raise HealpixError("latitude out of range")
    phi = lng / RADIAN
    theta = (90.0 - lat) / RADIAN
    ipix = ang2pix_nest(nside, theta, phi) if nest else ang2pix_ring(nside, theta, phi)
    return ipix + 1


def row2ang(row: int, nest: bool, nside: int):
    if nside < 1 or nside > NS_MAX:
        raise HealpixError("nside out of range")
    if row < 1 or row > 12 * nside * nside:
        raise HealpixError("row out of range")
    theta, phi = (pix2ang_nest(nside, row - 1) if nest
                  else pix2ang_ring(nside, row - 1))
    return phi * RADIAN, 90.0 - theta * RADIAN
