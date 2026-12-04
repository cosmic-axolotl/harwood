"""daolib's numerical helpers: invers.f, mvmul.x, pctile.f.

Matrices are held as IRAF's Fortran ones read: a[r-1, c-1] is a(r, c). Only the
leading n x n block of a larger array is used, as invers' `max` argument has it.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import numpy as np

from ..jit import jit

f32 = np.float32


@jit
def invers(a, n):
    """invers: invert the leading n x n block of `a` in place, in single precision,
    by Stetson's elimination without pivoting. Returns iflag: 1 if a zero turned up
    on the diagonal (the matrix is left half done, as in IRAF), 0 otherwise."""
    for i in range(n):
        if a[i, i] == f32(0.0):
            return 1
        a[i, i] = f32(f32(1.0) / a[i, i])
        for j in range(n):
            if j == i:
                continue
            a[j, i] = f32(-a[j, i] * a[i, i])
            for k in range(n):
                if k == i:
                    continue
                a[j, k] = f32(a[j, k] + f32(a[j, i] * a[i, k]))
        for k in range(n):
            if k == i:
                continue
            a[i, k] = f32(a[i, k] * a[i, i])
    return 0


@jit
def mvmul(a, n, v, out):
    """mvmul: out[i] = sum over j of a(j, i) v(j), summed in double, stored real."""
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += np.float64(a[j, i]) * np.float64(v[j])
        out[i] = f32(s)


@jit
def pctile(datum, n, npct):
    """pctile: the npct-th smallest of datum[0:n] (npct 1-based), by Stetson's
    partial quicksort, which reorders datum as IRAF's does."""
    npct = max(1, min(n, npct))
    limlo = 1
    limhi = n
    while True:
        dkey = datum[limlo - 1]
        lo = limlo
        hi = limhi
        while True:
            # 101: move hi down to a datum no larger than the key.
            while lo != hi and datum[hi - 1] > dkey:
                hi -= 1
            if lo == hi:
                break
            datum[lo - 1] = datum[hi - 1]
            lo += 1
            # 110: move lo up to a datum no smaller than the key.
            while lo != hi and datum[lo - 1] < dkey:
                lo += 1
            if lo == hi:
                break
            datum[hi - 1] = datum[lo - 1]
            hi -= 1
        datum[lo - 1] = dkey
        if npct < lo:
            limhi = lo - 1
        elif npct > lo:
            limlo = lo + 1
        else:
            return datum[lo - 1]


@jit
def quick(datum, n, index):
    """quick: sort datum[0:n] in place by Stetson's quicksort, index[i] (1-based) the
    place the i-th sorted value came from. Returns ier: -1 if its stack of 28 ran out
    (the data then only partly sorted, as in IRAF)."""
    stklo = np.zeros(28, dtype=np.int64)
    stkhi = np.zeros(28, dtype=np.int64)
    for i in range(n):
        index[i] = i + 1
    if n <= 0:
        return 0
    nstak = 0
    limlo = 1
    limhi = n
    while True:
        dkey = datum[limlo - 1]
        ikey = index[limlo - 1]
        lo = limlo
        hi = limhi
        while True:
            while lo != hi and datum[hi - 1] > dkey:
                hi -= 1
            if lo == hi:
                break
            datum[lo - 1] = datum[hi - 1]
            index[lo - 1] = index[hi - 1]
            lo += 1
            while lo != hi and datum[lo - 1] < dkey:
                lo += 1
            if lo == hi:
                break
            datum[hi - 1] = datum[lo - 1]
            index[hi - 1] = index[lo - 1]
            hi -= 1
        datum[lo - 1] = dkey
        index[lo - 1] = ikey
        pop = False
        if (limhi - lo) > (lo - limlo):
            # The upper subarray is the longer.
            if (limhi - lo) <= 1:
                pop = True
            elif (lo - limlo) >= 2:
                if nstak >= 28:
                    return -1
                stklo[nstak] = lo + 1
                stkhi[nstak] = limhi
                nstak += 1
                limhi = lo - 1
            else:
                limlo = lo + 1
        else:
            if (lo - limlo) <= 1:
                pop = True
            elif (limhi - lo) >= 2:
                if nstak >= 28:
                    return -1
                stklo[nstak] = limlo
                stkhi[nstak] = lo - 1
                nstak += 1
                limlo = lo + 1
            else:
                limhi = lo - 1
        if pop:
            if nstak <= 0:
                return 0
            nstak -= 1
            limlo = stklo[nstak]
            limhi = stkhi[nstak]
