"""daoedit's measurement: the radial profile of the star at the cursor, its sky, FWHM
and counts -- daoedit/dperprofile.x (dp_erprofile, dp_rcenter, dp_rprofile,
dp_rskyval, dp_aprcounts, dp_crprofile, dp_vcentroid, dp_aprint).

What the 'a' key prints, a line per star, for choosing datapars' fwhmpsf and sigma and
the sky annulus. The arithmetic is IRAF's, in single precision.

dp_colsum indexes its box transposed (raster[i,j] for raster[j,i]); in a square box
that is the same sum, but where the box is cut by the edge of the image it is not:
the y profile then reads across rows, as IRAF's does, and the part IRAF would read
outside its buffer counts as zero.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..igsfit import aavg

f32 = np.float32
MAX_REAL = f32(3.402823e38)
BANNER = "# XCENTER YCENTER       SKY SKYSIGMA    FWHM   COUNTS     MAG"


def _nint(v) -> int:
    return int(math.floor(float(v) + 0.5)) if v >= 0 else -int(math.floor(-float(v) + 0.5))


def _box(img, xinit, yinit, half_box):
    nrows, ncols = img.shape
    x1 = int(f32(max(f32(xinit - f32(half_box)), f32(1.0)) + f32(0.5)))
    x2 = int(f32(min(f32(xinit + f32(half_box)), f32(ncols)) + f32(0.5)))
    y1 = int(f32(max(f32(yinit - f32(half_box)), f32(1.0)) + f32(0.5)))
    y2 = int(f32(min(f32(yinit + f32(half_box)), f32(nrows)) + f32(0.5)))
    if x1 > min(x2, ncols) or y1 > min(y2, nrows) or x2 < 1 or y2 < 1:
        # imgs2r's 'Pixel subscript out of bounds', where IRAF's daoedit stops.
        raise IndexError(f"the box at {float(xinit):g}, {float(yinit):g} is off the image")
    return x1, x2, y1, y2


def _vcentroid(vector) -> np.float32:
    cont, _ = aavg(vector)
    cont = f32(cont)
    sum1 = sum2 = f32(0.0)
    for i, v in enumerate(vector, start=1):
        if v > cont:
            sum1 = f32(sum1 + f32(f32(i - 1) * f32(v - cont)))
            sum2 = f32(sum2 + f32(v - cont))
    with np.errstate(divide="ignore", invalid="ignore"):
        return f32(sum1 / sum2)


def rcenter(img, xstart, ystart, boxsize):
    """dp_rcenter: the marginal centroid, done twice (from the new centre if the
    first moved more than a pixel)."""
    half_box = (boxsize - 1) // 2
    xinit, yinit = f32(xstart), f32(ystart)
    xc = yc = f32(0.0)
    for attempt in (1, 2):
        x1, x2, y1, y2 = _box(img, xinit, yinit, half_box)
        nx, ny = x2 - x1 + 1, y2 - y1 + 1
        raster = img[y1 - 1:y2, x1 - 1:x2]
        flat = raster.reshape(-1)
        xv = np.zeros(nx, dtype=f32)
        yv = np.zeros(ny, dtype=f32)
        for i in range(ny):                      # dp_rowsum
            for j in range(nx):
                xv[j] = f32(xv[j] + raster[i, j])
        for i in range(1, ny + 1):               # dp_colsum, as IRAF indexes it
            for j in range(1, min(nx, ny) + 1):
                k = (i - 1) + (j - 1) * nx
                v = flat[k] if k < flat.size else f32(0.0)
                yv[j - 1] = f32(yv[j - 1] + v)
        xc = f32(_vcentroid(xv) + f32(x1))
        yc = f32(_vcentroid(yv) + f32(y1))
        if attempt == 1 and (abs(f32(xc - xinit)) > 1.0 or abs(f32(yc - yinit)) > 1.0):
            xinit, yinit = xc, yc
    return xc, yc


def rprofile(img, xc, yc, rboxsize, pradius):
    """dp_rprofile and dp_rivectors: (radius, intensity) of the pixels within
    pradius, in IRAF's order."""
    half_box = (rboxsize - 1) // 2
    x1, x2, y1, y2 = _box(img, xc, yc, half_box)
    nx, ny = x2 - x1 + 1, y2 - y1 + 1
    a = img[y1 - 1:y2, x1 - 1:x2]
    pr2 = f32(pradius * pradius)
    radius, intensity = [], []
    for i in range(1, ny + 1):
        t = f32(f32(f32(yc - f32(y1)) + f32(1.0)) - f32(i))
        dy2 = f32(t * t)
        for j in range(1, nx + 1):
            t = f32(f32(f32(xc - f32(x1)) + f32(1.0)) - f32(j))
            r2 = f32(f32(t * t) + dy2)
            if r2 > pr2:
                continue
            radius.append(f32(math.sqrt(np.float64(r2))))
            intensity.append(a[i - 1, j - 1])
    return np.array(radius, dtype=f32), np.array(intensity, dtype=f32)


def _median(sky, n):
    if n % 2 == 0:
        return f32(f32(0.5) * f32(sky[(n + 1) // 2 - 1] + sky[(n + 1) // 2]))
    return f32(sky[(n + 1) // 2 - 1])


def rskyval(radius, intensity, iannulus, oannulus):
    """dp_rskyval: the mean, median and sigma of the annulus, once clipped."""
    sky = np.sort(np.array([v for r, v in zip(radius, intensity, strict=True)
                            if not (r < iannulus or r > oannulus)], dtype=f32))
    nsky = sky.size
    if nsky == 0:
        mean = median = sigma = f32(0.0)
        # IRAF goes on with Memr[skypix] undefined; nothing is left to clip.
        return mean, median, sigma
    mean, sigma = (f32(v) for v in aavg(sky))
    median = _median(sky, nsky)
    span = min(f32(median - sky[0]), f32(sky[-1] - median), f32(f32(3.0) * sigma))
    slocut = f32(median - span)
    shicut = f32(median + span)
    il = next((i for i in range(1, nsky + 1) if sky[i - 1] >= slocut), nsky + 1)
    ih = next((i for i in range(nsky, 0, -1) if sky[i - 1] <= shicut), 0)
    ngood = ih - il + 1
    if ngood < nsky:
        if ngood <= 0:
            return f32(0.0), f32(0.0), f32(0.0)
        part = sky[il - 1:ih]
        mean, sigma = (f32(v) for v in aavg(part))
        median = _median(part, ngood)
    return mean, median, sigma


def crprofile(radius, intensity, nbins, rmin, rmax, prad, irad):
    """dp_crprofile: the binned profile and the FWHM where it falls to half."""
    nr = np.zeros(nbins, dtype=np.int64)
    rcen = np.zeros(nbins, dtype=f32)
    pmean = np.zeros(nbins, dtype=f32)
    integral = np.zeros(nbins, dtype=f32)
    dr = f32(f32(nbins - 1) / f32(rmax - rmin))
    for r, v in zip(radius, intensity, strict=True):
        if r < rmin or r > rmax:
            continue
        b = int(f32(f32(r - rmin) * dr))
        nr[b] += 1
        pmean[b] = f32(pmean[b] + v)
        rcen[b] = f32(rcen[b] + r)
    for i in range(1, nbins):
        integral[i] = f32(integral[i - 1] + pmean[i - 1])
    b = int(f32(f32(irad - rmin) * dr)) + 1
    inorm = integral[min(b, nbins) - 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        integral = (integral / inorm).astype(f32)
    pnorm = -MAX_REAL
    for r, v in zip(radius, intensity, strict=True):
        if r > prad:
            continue
        if v > pnorm:
            pnorm = v
    for i in range(nbins):
        if nr[i] <= 0:
            rcen[i] = f32(f32(f32(f32(i + 1) - f32(1.0)) + f32(0.5)) / dr)
            pmean[i] = f32(0.0) if (rcen[i] < rmin or rcen[i] > rmax) else pnorm
        else:
            rcen[i] = f32(rcen[i] / f32(nr[i]))
            pmean[i] = f32(pmean[i] / f32(nr[i]))
    pmean = (pmean / pnorm).astype(f32)
    i = 1
    while i <= nbins:
        if pmean[i - 1] != 0.0 and pmean[i - 1] < 0.5:
            break
        i += 1
    if i > nbins:
        i = nbins           # the loop leaves i at nbins + 1; IRAF's tests use nbins
    if i == 1:
        fwhm = f32(f32(2.0) * rcen[0])
    elif i == nbins and pmean[nbins - 1] >= 0.5:
        fwhm = f32(f32(2.0) * rcen[nbins - 1])
    elif pmean[i - 2] == pmean[i - 1]:
        fwhm = f32(rcen[i - 2] + rcen[i - 1])
    else:
        fwhm = f32(f32(2.0) * f32(f32(f32(rcen[i - 1] * f32(f32(0.5) - pmean[i - 2]))
                                      + f32(rcen[i - 2] * f32(pmean[i - 1] - f32(0.5))))
                                  / f32(pmean[i - 1] - pmean[i - 2])))
    return fwhm, pnorm, inorm, rcen, pmean, integral


@dataclass
class Profile:
    xcenter: np.float32
    ycenter: np.float32
    mean: np.float32
    median: np.float32
    sigma: np.float32
    fwhmpsf: np.float32
    counts: np.float32
    radius: np.ndarray
    intensity: np.ndarray        # sky subtracted
    iannulus: np.float32
    oannulus: np.float32
    apradius: np.float32

    @property
    def mag(self):
        return None if self.counts <= 0.0 else f32(-2.5 * math.log10(float(self.counts)))

    def line(self) -> str:
        """dp_aprint."""
        from .text import fprintf, real

        return fprintf("  %7.2f %7.2f  %8.1f %8.2f  %6.2f %8.1f %7.3f", real(self.xcenter),
                       real(self.ycenter), real(self.median), real(self.sigma),
                       real(self.fwhmpsf), real(self.counts), real(self.mag))


def erprofile(img, xinit, yinit, scale, cbox, annulus, dannulus, apertures):
    """dp_erprofile without its plot: the measurement, or None ('No data for
    computing radial profile')."""
    img = np.asarray(img, dtype=f32)
    scale = f32(1.0) if scale <= 0.0 else f32(f32(1.0) / f32(scale))
    cboxsize = int(f32(f32(scale * f32(cbox)) + f32(1.0)))
    if cboxsize % 2 == 0:
        cboxsize += 1
    xc, yc = rcenter(img, xinit, yinit, cboxsize)
    pradius = f32(scale * f32(f32(f32(annulus) + f32(dannulus)) + f32(1.0)))
    rboxsize = 2 * _nint(f32(pradius + f32(1.0))) + 1
    radius, intensity = rprofile(img, xc, yc, rboxsize, pradius)
    if radius.size <= 0:
        return None
    iann = f32(scale * f32(annulus))
    oann = f32(iann + f32(scale * f32(dannulus)))
    mean, median, sigma = rskyval(radius, intensity, iann, oann)
    intensity = (intensity - median).astype(f32)
    apradius = f32(scale * f32(apertures[-1]))
    counts = f32(0.0)
    for r, v in zip(radius, intensity, strict=True):
        if r > apradius:
            continue
        counts = f32(counts + v)
    nbins = int(f32(f32(pradius / f32(0.5)) + f32(0.5)))
    fwhm, *_ = crprofile(radius, intensity, nbins, f32(0.0), pradius,
                         f32((cboxsize - 1) // 2), iann)
    return Profile(xc, yc, mean, median, sigma, fwhm, counts, radius, intensity, iann,
                   oann, apradius)
