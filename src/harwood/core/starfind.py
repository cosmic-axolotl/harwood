"""IRAF's starfind (images.imcoords), ported from sffind.x and sfconvolve.x.

The image, extended at its edges (nearest, constant, reflect or wrap), is
correlated in blocks with the kernel that measures the amplitude of a
gaussian of the given HWHM (sf_fconvolve), or, with datamin / datamax given,
with that kernel renormalised over the good pixels alone (sf_gconvolve). A
pixel is an object when its density reaches threshold and no pixel within
sepmin of it exceeds it; its centre, magnitude, area, size, ellipticity,
position angle and sharpness come from the moments of the pixels above the
mean under the kernel (sf_moments), and sf_test keeps those inside the
block and the limits.

Everything is IRAF's single precision where IRAF's is, the moments' sums in
double; an int and a real make a real, so dx and dy in the second moments
are single precision too.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .apphot_text import fprintf

f32 = np.float32
HWHM_TO_SIGMA = f32(0.8493218)
RMIN = f32(2.001)
MAX_REAL = f32(3.402823e38)
INDEFR = f32(1.6e38)
LN_2 = float(f32(0.69314718055994530942))
RADIAN = float(f32(57.295779513082320877))


@dataclass
class Kernel:
    gauss: np.ndarray       #: gkernel [ny, nx]
    normal: np.ndarray      #: ngkernel
    skip: np.ndarray        #: True where skip == YES
    sumg: np.float32
    sumgsq: np.float32
    pixels: np.float32
    denom: np.float32
    sgop: np.float32
    relerr: np.float32


def egparams(sigma, ratio, theta, nsigma):
    """sf_egparams: (a, b, c, f, nx, ny), in reals."""
    sigma, ratio, nsigma = f32(sigma), f32(ratio), f32(nsigma)
    sx2 = f32(sigma * sigma)
    sy2 = f32(f32(ratio * sigma) ** 2)
    cost = f32(math.cos(float(f32(f32(theta) / f32(RADIAN)))))
    sint = f32(math.sin(float(f32(f32(theta) / f32(RADIAN)))))
    f = f32(f32(nsigma * nsigma) / f32(2.0))
    if ratio == 0.0:
        if theta in (0.0, 180.0):
            a, b, c = f32(f32(1.0) / sx2), f32(0.0), f32(0.0)
        elif theta == 90.0:
            a, b, c = f32(0.0), f32(0.0), f32(f32(1.0) / sx2)
        else:
            raise ValueError("SF_EGPARAMS: Cannot make 1D Gaussian.")
        nx = 2 * int(max(f32(f32(sigma * nsigma) * abs(cost)), RMIN)) + 1
        ny = 2 * int(max(f32(f32(sigma * nsigma) * abs(sint)), RMIN)) + 1
    else:
        a = f32(f32(cost * cost) / sx2 + f32(sint * sint) / sy2)
        b = f32(f32(f32(f32(2.0) * f32(f32(f32(1.0) / sx2) - f32(f32(1.0) / sy2))) * cost)
                * sint)
        c = f32(f32(sint * sint) / sx2 + f32(cost * cost) / sy2)
        discrim = f32(f32(b * b) - f32(f32(f32(4.0) * a) * c))
        nx = 2 * int(max(f32(math.sqrt(float(f32(f32(f32(f32(-8.0) * c) * f) / discrim)))),
                         RMIN)) + 1
        ny = 2 * int(max(f32(math.sqrt(float(f32(f32(f32(f32(-8.0) * a) * f) / discrim)))),
                         RMIN)) + 1
    return a, b, c, f, nx, ny


def egkernel(nx: int, ny: int, a, b, c, f) -> Kernel:
    """sf_egkernel."""
    x0, y0 = nx // 2 + 1, ny // 2 + 1
    gk = np.zeros((ny, nx), dtype=f32)
    ngk = np.zeros((ny, nx), dtype=f32)
    skip = np.zeros((ny, nx), dtype=bool)
    sumg = sumgsq = pixels = f32(0.0)
    for j in range(1, ny + 1):
        y = j - y0
        rjsq = f32(y * y)
        for i in range(1, nx + 1):
            x = i - x0
            rsq = f32(math.sqrt(float(f32(f32(x * x) + rjsq))))
            ef = f32(f32(0.5) * f32(f32(f32(a * f32(x * x)) + f32(c * f32(y * y)))
                                    + f32(f32(b * f32(x)) * f32(y))))
            g = f32(math.exp(float(f32(-1.0) * ef)))
            gk[j - 1, i - 1] = g
            if ef <= f or rsq <= RMIN:
                ngk[j - 1, i - 1] = g
                sumg = f32(sumg + g)
                sumgsq = f32(sumgsq + f32(g * g))
                pixels = f32(pixels + f32(1.0))
            else:
                skip[j - 1, i - 1] = True
    denom = f32(sumgsq - f32(f32(sumg * sumg) / pixels))
    sgop = f32(sumg / pixels)
    inside = ~skip
    ngk[inside] = ((gk[inside] - sgop).astype(f32) / denom).astype(f32)
    relerr = f32(math.sqrt(float(f32(f32(1.0) / denom))))
    return Kernel(gk, ngk, skip, sumg, sumgsq, pixels, denom, sgop, relerr)


def _convolve(rows: np.ndarray, k: Kernel, npix: int, dmin, dmax, renorm: bool):
    """One line of sf_fconvolve (sf_skcnvr per kernel row) or sf_gconvolve
    (sf_gdsum, sf_gdavg): rows are the nyk image lines under the kernel."""
    nyk, nxk = k.normal.shape
    kern = k.gauss if renorm else k.normal
    out = np.zeros(npix, dtype=f32)
    if not renorm:
        for i in range(nyk):
            for j in range(nxk):
                if k.skip[i, j]:
                    continue
                out = (out + (rows[i, j:j + npix] * kern[i, j]).astype(f32)).astype(f32)
        return out
    sd = np.zeros(npix, dtype=f32)
    sg = np.full(npix, k.sumg, dtype=f32)
    sgsq = np.full(npix, k.sumgsq, dtype=f32)
    p = np.full(npix, k.pixels, dtype=f32)
    for i in range(nyk):
        for j in range(nxk):
            if k.skip[i, j]:
                continue
            kv = kern[i, j]
            data = rows[i, j:j + npix]
            bad = (data < dmin) | (data > dmax)
            sgsq = np.where(bad, (sgsq - f32(kv * kv)).astype(f32), sgsq)
            sg = np.where(bad, (sg - kv).astype(f32), sg)
            p = np.where(bad, (p - f32(1.0)).astype(f32), p)
            out = np.where(bad, out, (out + (kv * data).astype(f32)).astype(f32))
            sd = np.where(bad, sd, (sd + data).astype(f32))
    res = np.zeros(npix, dtype=f32)
    with np.errstate(all="ignore"):
        partial = p < k.pixels
        sgsq2 = (sgsq - ((sg * sg).astype(f32) / p).astype(f32)).astype(f32)
        a = ((out - ((sg * sd).astype(f32) / p).astype(f32)).astype(f32)
             / sgsq2).astype(f32)
        full = ((out - (k.sgop * sd).astype(f32)).astype(f32) / k.denom).astype(f32)
    res = np.where(p > 1.5, np.where(partial, np.where(sgsq2 != 0.0, a, f32(0.0)), full),
                   f32(0.0)).astype(f32)
    return res


def convolve(padded: np.ndarray, c1, c2, l1, l2, bwidth, k: Kernel, nbnd: int, dmin, dmax,
             renorm: bool):
    """sf_fconvolve / sf_gconvolve for one block: (imbuf, denbuf), [line, col],
    padded being the image extended by nbnd pixels on every side."""
    nyk, nxk = k.normal.shape
    col1 = c1 - nxk // 2 - bwidth
    col2 = c2 + nxk // 2 + bwidth
    line1 = l1 - bwidth - nyk // 2
    nlines = l2 - l1 + 1 + 2 * (nyk // 2 + bwidth)
    imbuf = padded[line1 - 1 + nbnd:line1 - 1 + nbnd + nlines,
                   col1 - 1 + nbnd:col2 + nbnd].astype(f32)
    ncols = imbuf.shape[1]
    npix = c2 - c1 + 2 * bwidth + 1
    denbuf = np.zeros((nlines, ncols), dtype=f32)
    for outline in range(1, l2 - l1 + 2 * bwidth + 2):
        rows = imbuf[outline - 1:outline - 1 + nyk]
        denbuf[outline + nyk // 2 - 1, nxk // 2:nxk // 2 + npix] = _convolve(
            rows, k, npix, dmin, dmax, renorm)
    return imbuf, denbuf


def detect(den: np.ndarray, row: int, ncols: int, sepmin: int, nxk: int, threshold):
    """sf_detect on denbuf line `row` (0-based)."""
    nxhalf = nxk // 2
    b2 = sepmin * sepmin
    cols = []
    i = 1 + nxhalf + sepmin
    while i <= ncols - nxhalf - sepmin:
        v = den[row, i - 1]
        ok = v >= threshold
        if ok:
            for jj in range(-sepmin, sepmin + 1):
                rj2 = jj * jj
                for kk in range(i - sepmin, i + sepmin + 1):
                    if (i - kk) ** 2 + rj2 <= b2 and v < den[row + jj, kk - 1]:
                        ok = False
                        break
                if not ok:
                    break
        if ok:
            cols.append(i)
            i += sepmin
        i += 1
    return cols


@dataclass
class Star:
    x: np.float32
    y: np.float32
    npix: int
    mag: np.float32
    size: np.float32
    ellip: np.float32
    theta: np.float32
    sharp: np.float32


def moments(data: np.ndarray, den: np.ndarray, skip: np.ndarray, col: int, datamin,
            datamax, hwhmpsf, xoff, yoff) -> Star:
    """sf_moments for one object: data and den are the nyk lines under the
    kernel, [j, column], col 1-based."""
    nyk, nxk = skip.shape
    xmiddle, ymiddle = 1 + nxk // 2, 1 + nyk // 2
    sumn, sumi = 0, 0.0
    for j in range(1, nyk + 1):
        for k in range(1, nxk + 1):
            if not skip[j - 1, k - 1]:
                continue
            pv = float(data[j - 1, col - xmiddle + k - 1])
            if pv < datamin or pv > datamax:
                continue
            sumi += pv
            sumn += 1
    if sumn <= 0:
        mean = float(f32(data[ymiddle - 1, col - 1] - den[ymiddle - 1, col - 1]))
    else:
        mean = sumi / sumn
    inside = []
    sumi, sumn, sumix, sumiy = 0.0, 0, 0.0, 0.0
    for j in range(1, nyk + 1):
        for k in range(1, nxk + 1):
            if skip[j - 1, k - 1]:
                continue
            pv = float(data[j - 1, col - xmiddle + k - 1])
            if pv < datamin or pv > datamax:
                continue
            pv -= mean
            if pv <= 0.0:
                continue
            sumi += pv
            sumix += (col - xmiddle + k) * pv
            sumiy += j * pv
            sumn += 1
            inside.append((j, k, pv))
    if sumi <= 0.0:
        x, y = f32(col), f32((1.0 + nyk) / 2.0)
        mag, npix = INDEFR, 0
    else:
        x, y = f32(sumix / sumi), f32(sumiy / sumi)
        mag = f32(-2.5 * math.log10(sumi))
        npix = sumn
    sxx = syy = sxy = 0.0
    for j, k, pv in inside:
        dy = float(f32(f32(j) - y))
        dx = float(f32(f32(col - xmiddle + k) - x))
        sxx += pv * dx * dx
        sxy += pv * dx * dy
        syy += pv * dy * dy
    size = ellip = theta = f32(0.0)
    sharp = INDEFR
    if sumi > 0.0:
        sxx, sxy, syy = sxx / sumi, sxy / sumi, syy / sumi
        r2 = sxx + syy
        if r2 > 0.0:
            size = f32(math.sqrt(LN_2 * r2))
            sharp = f32(size / f32(hwhmpsf))
            diff = sxx - syy
            ellip = f32(math.sqrt(diff * diff + 4.0 * sxy * sxy) / r2)
            if diff == 0.0 and sxy == 0.0:
                theta = f32(0.0)
            else:
                theta = f32(0.5 * math.atan2(2.0 * sxy, diff) * RADIAN)
            if theta < 0.0:
                theta = f32(theta + f32(180.0))
    return Star(f32(x + f32(xoff)), f32(y + f32(yoff)), npix, mag, size, ellip, theta,
                sharp)


def passes(s: Star, c1, c2, l1, l2, nmin, maglo, maghi, roundlo, roundhi, sharplo,
           sharphi) -> bool:
    """sf_test."""
    if s.x < c1 or s.x > c2 or s.y < l1 or s.y > l2:
        return False
    if s.npix < nmin:
        return False
    if s.mag < maglo or s.mag > maghi:
        return False
    if s.ellip < roundlo or s.ellip > roundhi:
        return False
    return s.sharp == INDEFR or sharplo <= s.sharp <= sharphi


def _r(v) -> float | None:
    return None if v == INDEFR else float(v)


def write_line(fmtstr: str, s: Star, ct, stid: int) -> str:
    """sf_write for one star."""
    args = [float(s.x), float(s.y)]
    if ct is not None:
        args += list(ct.c2(float(s.x), float(s.y)))
    args += [_r(s.mag), s.npix, float(s.size), float(s.ellip), float(s.theta),
             _r(s.sharp), stid]
    return fprintf(fmtstr, *args)


def find(data: np.ndarray, hwhmpsf, threshold, datamin, datamax, fradius, sepmin,
         npixmin, maglo, maghi, roundlo, roundhi, sharplo, sharphi, boundary: str,
         constant, nxblock, nyblock, fmtstr: str, ct, star_lines):
    """sf_find's loop over blocks; star_lines(text) gets each star's line.
    Returns the number found."""
    hwhm = f32(hwhmpsf)
    sigma = f32(HWHM_TO_SIGMA * hwhm)
    nsigma = f32(f32(fradius) / HWHM_TO_SIGMA)
    a, b, c, f, fwidth, _ = egparams(sigma, 1.0, 0.0, nsigma)
    swidth = max(2, int(f32(f32(sepmin) * hwhm) + f32(0.5)))
    renorm = not (datamin is None and datamax is None)
    dmin = -MAX_REAL if datamin is None else f32(datamin)
    dmax = MAX_REAL if datamax is None else f32(datamax)
    lo = -MAX_REAL if maglo is None else f32(maglo)
    hi = MAX_REAL if maghi is None else f32(maghi)
    ny_len, nx_len = data.shape
    nbnd = 1 + fwidth // 2 + swidth
    mode = {"nearest": "edge", "reflect": "reflect", "wrap": "wrap",
            "constant": "constant"}[boundary]
    kw = {"constant_values": float(constant)} if mode == "constant" else {}
    padded = np.pad(data.astype(f32), nbnd, mode=mode, **kw)
    nxb = nx_len if nxblock is None else nxblock
    nyb = ny_len if nyblock is None else nyblock
    k = egkernel(fwidth, fwidth, a, b, c, f)
    stid = 1
    for l1 in range(1, ny_len + 1, nyb):
        l2 = min(ny_len, l1 + nyb - 1)
        for c1 in range(1, nx_len + 1, nxb):
            c2 = min(nx_len, c1 + nxb - 1)
            imbuf, denbuf = convolve(padded, c1, c2, l1, l2, swidth, k, nbnd, dmin, dmax,
                                     renorm)
            nlines, ncols = imbuf.shape
            ntotal = 0
            for inline in range(1 + swidth + fwidth // 2, nlines - swidth - fwidth // 2 + 1):
                cols = detect(denbuf, inline - 1, ncols, swidth, fwidth, f32(threshold))
                if not cols:
                    continue
                r0 = inline - fwidth // 2 - 1
                xoff = f32(-swidth - fwidth // 2 + c1 - 1)
                yoff = f32(inline - swidth - fwidth + l1 - 1)
                stars = [moments(imbuf[r0:r0 + fwidth], denbuf[r0:r0 + fwidth], k.skip,
                                 col, dmin, dmax, hwhm, xoff, yoff) for col in cols]
                kept = [s for s in stars
                        if passes(s, f32(c1 - 0.5), f32(c2 + 0.5), f32(l1 - 0.5),
                                  f32(l2 + 0.5), npixmin, lo, hi, f32(roundlo),
                                  f32(roundhi), f32(sharplo), f32(sharphi))]
                for n, s in enumerate(kept):
                    star_lines(write_line(fmtstr, s, ct, ntotal + stid + n))
                ntotal += len(kept)
            stid += ntotal
    return stid - 1
