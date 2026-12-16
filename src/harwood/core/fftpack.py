"""FFTPACK as IRAF compiles it (math/fftpack, Swarztrauber's Fortran, single
precision): rffti / rfftf / rfftb and cffti / cfftf, for the lengths fxcor
uses -- powers of two, which factor into fours and a two.

Each operation is a REAL one, rounded to single precision as it is made, in
FFTPACK's own order; the twiddle factors are COS and SIN of a REAL argument,
which f2c computes in double and rounds back. That is what makes fxcor's
correlation come out bit for bit as IRAF's: numpy's or scipy's transforms are
the same mathematics in another order and another precision.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math

import numpy as np

from .jit import jit

f32 = np.float32


def _factor(n: int, ntryh) -> list[int]:
    """rffti1 / cffti1's factorization: the tries in order, a two moved first."""
    nl, fac, j = n, [], 0
    while nl != 1:
        j += 1
        ntry = ntryh[j - 1] if j <= 4 else ntryh[3] + 2 * (j - 4)
        while nl % ntry == 0:
            fac.append(ntry)
            nl //= ntry
            if ntry == 2 and len(fac) > 1:
                fac.insert(0, fac.pop())
            if nl == 1:
                break
    for p in fac:
        if p not in (2, 4):
            raise ValueError(f"fftpack: length {n} is not a power of two")
    return fac


def rffti(n: int):
    """RFFTI1: (wa, factors)."""
    fac = _factor(n, (4, 2, 3, 5))
    wa = np.zeros(n, dtype=f32)
    argh = f32(f32(6.28318530717959) / f32(n))
    is_ = 0
    l1 = 1
    for k1 in range(len(fac) - 1):
        ip = fac[k1]
        ld = 0
        l2 = l1 * ip
        ido = n // l2
        for _ in range(ip - 1):
            ld += l1
            i = is_
            argld = f32(f32(ld) * argh)
            fi = f32(0.0)
            for _ii in range(3, ido + 1, 2):
                i += 2
                fi = f32(fi + f32(1.0))
                arg = f32(fi * argld)
                wa[i - 2] = f32(math.cos(float(arg)))
                wa[i - 1] = f32(math.sin(float(arg)))
            is_ += ido
        l1 = l2
    return wa, np.array(fac, dtype=np.int64)


def cffti(n: int):
    """CFFTI1: (wa of 2n, factors)."""
    fac = _factor(n, (3, 4, 2, 5))
    wa = np.zeros(2 * n, dtype=f32)
    argh = f32(f32(6.28318530717959) / f32(n))
    i = 2
    l1 = 1
    for ip in fac:
        ld = 0
        l2 = l1 * ip
        ido = n // l2
        idot = ido + ido + 2
        for _ in range(ip - 1):
            wa[i - 2] = f32(1.0)
            wa[i - 1] = f32(0.0)
            ld += l1
            fi = f32(0.0)
            argld = f32(f32(ld) * argh)
            for _ii in range(4, idot + 1, 2):
                i += 2
                fi = f32(fi + f32(1.0))
                arg = f32(fi * argld)
                wa[i - 2] = f32(math.cos(float(arg)))
                wa[i - 1] = f32(math.sin(float(arg)))
        l1 = l2
    return wa, np.array(fac, dtype=np.int64)


# ----------------------------------------------------------------- real, forward

@jit
def _radf2(ido, l1, cc, co, ch, ho, wa, wo):
    # CC(IDO,L1,2), CH(IDO,2,L1)
    for k in range(1, l1 + 1):
        a = cc[co + ido * (k - 1)]
        b = cc[co + ido * ((k - 1) + l1)]
        ch[ho + ido * (2 * (k - 1))] = a + b
        ch[ho + (ido - 1) + ido * (1 + 2 * (k - 1))] = a - b
    if ido < 2:
        return
    if ido > 2:
        idp2 = ido + 2
        for k in range(1, l1 + 1):
            for i in range(3, ido + 1, 2):
                ic = idp2 - i
                c1 = co + ido * (k - 1)
                c2 = co + ido * ((k - 1) + l1)
                h1 = ho + ido * (2 * (k - 1))
                h2 = ho + ido * (1 + 2 * (k - 1))
                tr2 = wa[wo + i - 3] * cc[c2 + i - 2] + wa[wo + i - 2] * cc[c2 + i - 1]
                ti2 = wa[wo + i - 3] * cc[c2 + i - 1] - wa[wo + i - 2] * cc[c2 + i - 2]
                ch[h1 + i - 1] = cc[c1 + i - 1] + ti2
                ch[h2 + ic - 1] = ti2 - cc[c1 + i - 1]
                ch[h1 + i - 2] = cc[c1 + i - 2] + tr2
                ch[h2 + ic - 2] = cc[c1 + i - 2] - tr2
        if ido % 2 == 1:
            return
    for k in range(1, l1 + 1):
        ch[ho + ido * (1 + 2 * (k - 1))] = -cc[co + (ido - 1) + ido * ((k - 1) + l1)]
        ch[ho + (ido - 1) + ido * (2 * (k - 1))] = cc[co + (ido - 1) + ido * (k - 1)]


@jit
def _radf4(ido, l1, cc, co, ch, ho, wa, w1, w2, w3, hsqt2):
    # CC(IDO,L1,4), CH(IDO,4,L1)
    for k in range(1, l1 + 1):
        c1 = cc[co + ido * (k - 1)]
        c2 = cc[co + ido * ((k - 1) + l1)]
        c3 = cc[co + ido * ((k - 1) + 2 * l1)]
        c4 = cc[co + ido * ((k - 1) + 3 * l1)]
        tr1 = c2 + c4
        tr2 = c1 + c3
        hb = ho + ido * (4 * (k - 1))
        ch[hb] = tr1 + tr2
        ch[hb + (ido - 1) + 3 * ido] = tr2 - tr1
        ch[hb + (ido - 1) + ido] = c1 - c3
        ch[hb + 2 * ido] = c4 - c2
    if ido < 2:
        return
    if ido > 2:
        idp2 = ido + 2
        for k in range(1, l1 + 1):
            b1 = co + ido * (k - 1)
            b2 = co + ido * ((k - 1) + l1)
            b3 = co + ido * ((k - 1) + 2 * l1)
            b4 = co + ido * ((k - 1) + 3 * l1)
            hb = ho + ido * (4 * (k - 1))
            for i in range(3, ido + 1, 2):
                ic = idp2 - i
                cr2 = wa[w1 + i - 3] * cc[b2 + i - 2] + wa[w1 + i - 2] * cc[b2 + i - 1]
                ci2 = wa[w1 + i - 3] * cc[b2 + i - 1] - wa[w1 + i - 2] * cc[b2 + i - 2]
                cr3 = wa[w2 + i - 3] * cc[b3 + i - 2] + wa[w2 + i - 2] * cc[b3 + i - 1]
                ci3 = wa[w2 + i - 3] * cc[b3 + i - 1] - wa[w2 + i - 2] * cc[b3 + i - 2]
                cr4 = wa[w3 + i - 3] * cc[b4 + i - 2] + wa[w3 + i - 2] * cc[b4 + i - 1]
                ci4 = wa[w3 + i - 3] * cc[b4 + i - 1] - wa[w3 + i - 2] * cc[b4 + i - 2]
                tr1 = cr2 + cr4
                tr4 = cr4 - cr2
                ti1 = ci2 + ci4
                ti4 = ci2 - ci4
                ti2 = cc[b1 + i - 1] + ci3
                ti3 = cc[b1 + i - 1] - ci3
                tr2 = cc[b1 + i - 2] + cr3
                tr3 = cc[b1 + i - 2] - cr3
                ch[hb + i - 2] = tr1 + tr2
                ch[hb + ic - 2 + 3 * ido] = tr2 - tr1
                ch[hb + i - 1] = ti1 + ti2
                ch[hb + ic - 1 + 3 * ido] = ti1 - ti2
                ch[hb + i - 2 + 2 * ido] = ti4 + tr3
                ch[hb + ic - 2 + ido] = tr3 - ti4
                ch[hb + i - 1 + 2 * ido] = tr4 + ti3
                ch[hb + ic - 1 + ido] = tr4 - ti3
        if ido % 2 == 1:
            return
    for k in range(1, l1 + 1):
        c1 = cc[co + (ido - 1) + ido * (k - 1)]
        c2 = cc[co + (ido - 1) + ido * ((k - 1) + l1)]
        c3 = cc[co + (ido - 1) + ido * ((k - 1) + 2 * l1)]
        c4 = cc[co + (ido - 1) + ido * ((k - 1) + 3 * l1)]
        ti1 = -hsqt2 * (c2 + c4)
        tr1 = hsqt2 * (c2 - c4)
        hb = ho + ido * (4 * (k - 1))
        ch[hb + (ido - 1)] = tr1 + c1
        ch[hb + (ido - 1) + 2 * ido] = c1 - tr1
        ch[hb + ido] = ti1 - c3
        ch[hb + 3 * ido] = ti1 + c3


@jit
def _rfftf1(n, c, ch, wa, fac, hsqt2):
    nf = fac.shape[0]
    na = 1
    l2 = n
    iw = n
    for k1 in range(1, nf + 1):
        kh = nf - k1
        ip = fac[kh]
        l1 = l2 // ip
        ido = n // l2
        iw = iw - (ip - 1) * ido
        na = 1 - na
        if ip == 4:
            ix2 = iw + ido
            ix3 = ix2 + ido
            if na == 0:
                _radf4(ido, l1, c, 0, ch, 0, wa, iw - 1, ix2 - 1, ix3 - 1, hsqt2)
            else:
                _radf4(ido, l1, ch, 0, c, 0, wa, iw - 1, ix2 - 1, ix3 - 1, hsqt2)
        else:
            if na == 0:
                _radf2(ido, l1, c, 0, ch, 0, wa, iw - 1)
            else:
                _radf2(ido, l1, ch, 0, c, 0, wa, iw - 1)
        l2 = l1
    if na == 1:
        return
    for i in range(n):
        c[i] = ch[i]


# ---------------------------------------------------------------- real, backward

@jit
def _radb2(ido, l1, cc, co, ch, ho, wa, wo):
    # CC(IDO,2,L1), CH(IDO,L1,2)
    for k in range(1, l1 + 1):
        a = cc[co + ido * (2 * (k - 1))]
        b = cc[co + (ido - 1) + ido * (1 + 2 * (k - 1))]
        ch[ho + ido * (k - 1)] = a + b
        ch[ho + ido * ((k - 1) + l1)] = a - b
    if ido < 2:
        return
    if ido > 2:
        idp2 = ido + 2
        for k in range(1, l1 + 1):
            c1 = co + ido * (2 * (k - 1))
            c2 = co + ido * (1 + 2 * (k - 1))
            h1 = ho + ido * (k - 1)
            h2 = ho + ido * ((k - 1) + l1)
            for i in range(3, ido + 1, 2):
                ic = idp2 - i
                ch[h1 + i - 2] = cc[c1 + i - 2] + cc[c2 + ic - 2]
                tr2 = cc[c1 + i - 2] - cc[c2 + ic - 2]
                ch[h1 + i - 1] = cc[c1 + i - 1] - cc[c2 + ic - 1]
                ti2 = cc[c1 + i - 1] + cc[c2 + ic - 1]
                ch[h2 + i - 2] = wa[wo + i - 3] * tr2 - wa[wo + i - 2] * ti2
                ch[h2 + i - 1] = wa[wo + i - 3] * ti2 + wa[wo + i - 2] * tr2
        if ido % 2 == 1:
            return
    for k in range(1, l1 + 1):
        a = cc[co + (ido - 1) + ido * (2 * (k - 1))]
        b = cc[co + ido * (1 + 2 * (k - 1))]
        ch[ho + (ido - 1) + ido * (k - 1)] = a + a
        ch[ho + (ido - 1) + ido * ((k - 1) + l1)] = -(b + b)


@jit
def _radb4(ido, l1, cc, co, ch, ho, wa, w1, w2, w3, sqrt2):
    # CC(IDO,4,L1), CH(IDO,L1,4)
    for k in range(1, l1 + 1):
        cb = co + ido * (4 * (k - 1))
        tr1 = cc[cb] - cc[cb + (ido - 1) + 3 * ido]
        tr2 = cc[cb] + cc[cb + (ido - 1) + 3 * ido]
        tr3 = cc[cb + (ido - 1) + ido] + cc[cb + (ido - 1) + ido]
        tr4 = cc[cb + 2 * ido] + cc[cb + 2 * ido]
        ch[ho + ido * (k - 1)] = tr2 + tr3
        ch[ho + ido * ((k - 1) + l1)] = tr1 - tr4
        ch[ho + ido * ((k - 1) + 2 * l1)] = tr2 - tr3
        ch[ho + ido * ((k - 1) + 3 * l1)] = tr1 + tr4
    if ido < 2:
        return
    if ido > 2:
        idp2 = ido + 2
        for k in range(1, l1 + 1):
            cb = co + ido * (4 * (k - 1))
            h1 = ho + ido * (k - 1)
            h2 = ho + ido * ((k - 1) + l1)
            h3 = ho + ido * ((k - 1) + 2 * l1)
            h4 = ho + ido * ((k - 1) + 3 * l1)
            for i in range(3, ido + 1, 2):
                ic = idp2 - i
                ti1 = cc[cb + i - 1] + cc[cb + ic - 1 + 3 * ido]
                ti2 = cc[cb + i - 1] - cc[cb + ic - 1 + 3 * ido]
                ti3 = cc[cb + i - 1 + 2 * ido] - cc[cb + ic - 1 + ido]
                tr4 = cc[cb + i - 1 + 2 * ido] + cc[cb + ic - 1 + ido]
                tr1 = cc[cb + i - 2] - cc[cb + ic - 2 + 3 * ido]
                tr2 = cc[cb + i - 2] + cc[cb + ic - 2 + 3 * ido]
                ti4 = cc[cb + i - 2 + 2 * ido] - cc[cb + ic - 2 + ido]
                tr3 = cc[cb + i - 2 + 2 * ido] + cc[cb + ic - 2 + ido]
                ch[h1 + i - 2] = tr2 + tr3
                cr3 = tr2 - tr3
                ch[h1 + i - 1] = ti2 + ti3
                ci3 = ti2 - ti3
                cr2 = tr1 - tr4
                cr4 = tr1 + tr4
                ci2 = ti1 + ti4
                ci4 = ti1 - ti4
                ch[h2 + i - 2] = wa[w1 + i - 3] * cr2 - wa[w1 + i - 2] * ci2
                ch[h2 + i - 1] = wa[w1 + i - 3] * ci2 + wa[w1 + i - 2] * cr2
                ch[h3 + i - 2] = wa[w2 + i - 3] * cr3 - wa[w2 + i - 2] * ci3
                ch[h3 + i - 1] = wa[w2 + i - 3] * ci3 + wa[w2 + i - 2] * cr3
                ch[h4 + i - 2] = wa[w3 + i - 3] * cr4 - wa[w3 + i - 2] * ci4
                ch[h4 + i - 1] = wa[w3 + i - 3] * ci4 + wa[w3 + i - 2] * cr4
        if ido % 2 == 1:
            return
    for k in range(1, l1 + 1):
        cb = co + ido * (4 * (k - 1))
        ti1 = cc[cb + ido] + cc[cb + 3 * ido]
        ti2 = cc[cb + 3 * ido] - cc[cb + ido]
        tr1 = cc[cb + (ido - 1)] - cc[cb + (ido - 1) + 2 * ido]
        tr2 = cc[cb + (ido - 1)] + cc[cb + (ido - 1) + 2 * ido]
        ch[ho + (ido - 1) + ido * (k - 1)] = tr2 + tr2
        ch[ho + (ido - 1) + ido * ((k - 1) + l1)] = sqrt2 * (tr1 - ti1)
        ch[ho + (ido - 1) + ido * ((k - 1) + 2 * l1)] = ti2 + ti2
        ch[ho + (ido - 1) + ido * ((k - 1) + 3 * l1)] = -sqrt2 * (tr1 + ti1)


@jit
def _rfftb1(n, c, ch, wa, fac, sqrt2):
    nf = fac.shape[0]
    na = 0
    l1 = 1
    iw = 1
    for k1 in range(1, nf + 1):
        ip = fac[k1 - 1]
        l2 = ip * l1
        ido = n // l2
        if ip == 4:
            ix2 = iw + ido
            ix3 = ix2 + ido
            if na == 0:
                _radb4(ido, l1, c, 0, ch, 0, wa, iw - 1, ix2 - 1, ix3 - 1, sqrt2)
            else:
                _radb4(ido, l1, ch, 0, c, 0, wa, iw - 1, ix2 - 1, ix3 - 1, sqrt2)
        else:
            if na == 0:
                _radb2(ido, l1, c, 0, ch, 0, wa, iw - 1)
            else:
                _radb2(ido, l1, ch, 0, c, 0, wa, iw - 1)
        na = 1 - na
        l1 = l2
        iw = iw + (ip - 1) * ido
    if na == 0:
        return
    for i in range(n):
        c[i] = ch[i]


# -------------------------------------------------------------- complex, forward

@jit
def _passf2(ido, l1, cc, ch, wa, wo):
    # CC(IDO,2,L1), CH(IDO,L1,2)
    if ido <= 2:
        for k in range(1, l1 + 1):
            cb = ido * (2 * (k - 1))
            ch[ido * (k - 1)] = cc[cb] + cc[cb + ido]
            ch[ido * ((k - 1) + l1)] = cc[cb] - cc[cb + ido]
            ch[1 + ido * (k - 1)] = cc[cb + 1] + cc[cb + 1 + ido]
            ch[1 + ido * ((k - 1) + l1)] = cc[cb + 1] - cc[cb + 1 + ido]
        return
    for k in range(1, l1 + 1):
        cb = ido * (2 * (k - 1))
        h1 = ido * (k - 1)
        h2 = ido * ((k - 1) + l1)
        for i in range(2, ido + 1, 2):
            ch[h1 + i - 2] = cc[cb + i - 2] + cc[cb + i - 2 + ido]
            tr2 = cc[cb + i - 2] - cc[cb + i - 2 + ido]
            ch[h1 + i - 1] = cc[cb + i - 1] + cc[cb + i - 1 + ido]
            ti2 = cc[cb + i - 1] - cc[cb + i - 1 + ido]
            ch[h2 + i - 1] = wa[wo + i - 2] * ti2 - wa[wo + i - 1] * tr2
            ch[h2 + i - 2] = wa[wo + i - 2] * tr2 + wa[wo + i - 1] * ti2


@jit
def _passf4(ido, l1, cc, ch, wa, w1, w2, w3):
    # CC(IDO,4,L1), CH(IDO,L1,4)
    if ido == 2:
        for k in range(1, l1 + 1):
            cb = ido * (4 * (k - 1))
            ti1 = cc[cb + 1] - cc[cb + 1 + 2 * ido]
            ti2 = cc[cb + 1] + cc[cb + 1 + 2 * ido]
            tr4 = cc[cb + 1 + ido] - cc[cb + 1 + 3 * ido]
            ti3 = cc[cb + 1 + ido] + cc[cb + 1 + 3 * ido]
            tr1 = cc[cb] - cc[cb + 2 * ido]
            tr2 = cc[cb] + cc[cb + 2 * ido]
            ti4 = cc[cb + 3 * ido] - cc[cb + ido]
            tr3 = cc[cb + ido] + cc[cb + 3 * ido]
            ch[ido * (k - 1)] = tr2 + tr3
            ch[ido * ((k - 1) + 2 * l1)] = tr2 - tr3
            ch[1 + ido * (k - 1)] = ti2 + ti3
            ch[1 + ido * ((k - 1) + 2 * l1)] = ti2 - ti3
            ch[ido * ((k - 1) + l1)] = tr1 + tr4
            ch[ido * ((k - 1) + 3 * l1)] = tr1 - tr4
            ch[1 + ido * ((k - 1) + l1)] = ti1 + ti4
            ch[1 + ido * ((k - 1) + 3 * l1)] = ti1 - ti4
        return
    for k in range(1, l1 + 1):
        cb = ido * (4 * (k - 1))
        h1 = ido * (k - 1)
        h2 = ido * ((k - 1) + l1)
        h3 = ido * ((k - 1) + 2 * l1)
        h4 = ido * ((k - 1) + 3 * l1)
        for i in range(2, ido + 1, 2):
            ti1 = cc[cb + i - 1] - cc[cb + i - 1 + 2 * ido]
            ti2 = cc[cb + i - 1] + cc[cb + i - 1 + 2 * ido]
            ti3 = cc[cb + i - 1 + ido] + cc[cb + i - 1 + 3 * ido]
            tr4 = cc[cb + i - 1 + ido] - cc[cb + i - 1 + 3 * ido]
            tr1 = cc[cb + i - 2] - cc[cb + i - 2 + 2 * ido]
            tr2 = cc[cb + i - 2] + cc[cb + i - 2 + 2 * ido]
            ti4 = cc[cb + i - 2 + 3 * ido] - cc[cb + i - 2 + ido]
            tr3 = cc[cb + i - 2 + ido] + cc[cb + i - 2 + 3 * ido]
            ch[h1 + i - 2] = tr2 + tr3
            cr3 = tr2 - tr3
            ch[h1 + i - 1] = ti2 + ti3
            ci3 = ti2 - ti3
            cr2 = tr1 + tr4
            cr4 = tr1 - tr4
            ci2 = ti1 + ti4
            ci4 = ti1 - ti4
            ch[h2 + i - 2] = wa[w1 + i - 2] * cr2 + wa[w1 + i - 1] * ci2
            ch[h2 + i - 1] = wa[w1 + i - 2] * ci2 - wa[w1 + i - 1] * cr2
            ch[h3 + i - 2] = wa[w2 + i - 2] * cr3 + wa[w2 + i - 1] * ci3
            ch[h3 + i - 1] = wa[w2 + i - 2] * ci3 - wa[w2 + i - 1] * cr3
            ch[h4 + i - 2] = wa[w3 + i - 2] * cr4 + wa[w3 + i - 1] * ci4
            ch[h4 + i - 1] = wa[w3 + i - 2] * ci4 - wa[w3 + i - 1] * cr4


@jit
def _cfftf1(n, c, ch, wa, fac):
    nf = fac.shape[0]
    na = 0
    l1 = 1
    iw = 1
    for k1 in range(1, nf + 1):
        ip = fac[k1 - 1]
        l2 = ip * l1
        ido = n // l2
        idot = ido + ido
        if ip == 4:
            ix2 = iw + idot
            ix3 = ix2 + idot
            if na == 0:
                _passf4(idot, l1, c, ch, wa, iw - 1, ix2 - 1, ix3 - 1)
            else:
                _passf4(idot, l1, ch, c, wa, iw - 1, ix2 - 1, ix3 - 1)
        else:
            if na == 0:
                _passf2(idot, l1, c, ch, wa, iw - 1)
            else:
                _passf2(idot, l1, ch, c, wa, iw - 1)
        na = 1 - na
        l1 = l2
        iw = iw + (ip - 1) * idot
    if na == 0:
        return
    for i in range(2 * n):
        c[i] = ch[i]


# ------------------------------------------------------------------ the calls

def rfftf(r: np.ndarray, plan=None) -> None:
    """RFFTF in place on the float32 array r."""
    n = r.size
    if n == 1:
        return
    wa, fac = plan if plan is not None else rffti(n)
    ch = np.zeros(n, dtype=f32)
    _rfftf1(n, r, ch, wa, fac, f32(.7071067811865475))


def rfftb(r: np.ndarray, plan=None) -> None:
    """RFFTB in place."""
    n = r.size
    if n == 1:
        return
    wa, fac = plan if plan is not None else rffti(n)
    ch = np.zeros(n, dtype=f32)
    _rfftb1(n, r, ch, wa, fac, f32(1.414213562373095))


def cfftf(c: np.ndarray, plan=None) -> None:
    """CFFTF in place on 2n interleaved float32 values."""
    n = c.size // 2
    if n == 1:
        return
    wa, fac = plan if plan is not None else cffti(n)
    ch = np.zeros(2 * n, dtype=f32)
    _cfftf1(n, c, ch, wa, fac)
