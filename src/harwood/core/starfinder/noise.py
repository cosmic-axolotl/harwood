"""The noise from the image itself: StarFinder's gauss_noise_std (with opt_histo,
remove_spike), histo and histo_hwhm -- XNoise_StDev's estimate, a Gaussian fitted to the
histogram of the image minus its 3 x 3 median.

The Gaussian is IDL's GAUSSFIT model (a Gaussian, plus a constant, a slope and a curvature
with NTERMS 4 to 6) fitted by least squares here (scipy's Levenberg-Marquardt to its
minimum); IDL's GAUSSFIT stops its own iterations a little before, so the widths agree to
about 1e-4, not to the last bit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import idl, search
from .idl import F4


def histogram(data, binsize, dmin, dmax):
    """HISTOGRAM(data, BINSIZE, MIN, MAX, REVERSE_INDICES) -> (h, members): bin
    floor((x - min) / binsize) for min <= x <= max, floor((max - min) / binsize) + 1 bins;
    members[k] the subscripts in bin k, in their order."""
    d = np.asarray(data, F4)
    binsize, dmin, dmax = F4(binsize), F4(dmin), F4(dmax)
    nbin = int(np.floor((dmax - dmin) / binsize)) + 1
    inside = (d >= dmin) & (d <= dmax)
    idx = np.floor((d - dmin) / binsize).astype(np.int64)
    idx = np.where(inside, np.minimum(idx, nbin - 1), -1)
    h = np.bincount(idx[inside], minlength=nbin)[:nbin]
    order = np.argsort(idx, kind="stable")
    sorted_idx = idx[order]
    members = []
    starts = np.searchsorted(sorted_idx, np.arange(nbin), side="left")
    ends = np.searchsorted(sorted_idx, np.arange(nbin), side="right")
    for k in range(nbin):
        members.append(order[starts[k]:ends[k]])
    return h.astype(np.int32), members


def histo(data, dmin, dmax, binsize):
    """HISTO -> (h, x, xmean): the counts, the bins' centres and the mean of each bin's
    values (its centre when it holds fewer than two)."""
    data = np.asarray(data, F4)
    h, members = histogram(data, binsize, dmin, dmax)
    rng = F4(F4(dmax) - F4(dmin))
    nbin = int(rng / F4(binsize)) + 1
    x = (idl.findgen(nbin) * F4(binsize) + F4(dmin) + F4(binsize) / F4(2)).astype(F4)
    xmean = np.zeros(h.size, F4)
    for n in range(h.size):
        m = members[n]
        xmean[n] = idl.mean(data[m]) if m.size >= 2 else x[n]
    return h, x, xmean


def histo_hwhm(h, increment):
    """HISTO_HWHM -> (half width, mode): from the highest bin (the last of equal ones)
    to where the counts drop to half, one way."""
    incr = increment if abs(increment) == 1 else -1
    s = idl.reverse(idl.sort(h))
    mode = int(s[0])
    threshold = F4(0.5) * F4(h[mode])
    lo_, hi_ = 0, h.size - 1
    k = mode
    while h[k] > threshold and lo_ < k < hi_:
        k += incr
    k = min(max(k - incr, lo_), hi_)
    return abs(mode - k), mode


def remove_spike(h):
    h = h.copy()
    w = int(np.argmax(h))
    if 0 < w < h.size - 1:
        h[w] = idl.iround((h[w - 1] + h[w + 1]) / F4(2))
    return h


def opt_histo(data, min_size=5, max_size=5, replace=True):
    """OPT_HISTO: the histogram binned finer, doubling, until its half widths each span
    min_size bins, then cut to max_size half widths about the mode -> (h, v, vmean)."""
    data = np.asarray(data, F4)
    max_nbin = data.size
    rng = F4(max(abs(data.min()), abs(data.max())))
    dmin, dmax = -rng, rng
    rng = F4(2) * rng
    nbin = 1
    while True:
        nbin *= 2
        binsize = F4(rng / F4(nbin))
        h, v, vmean = histo(data, dmin, dmax, binsize)
        if replace:
            h = remove_spike(h)
        lw, mode = histo_hwhm(h, -1)
        rw, _ = histo_hwhm(h, +1)
        if min(lw, rw) >= min_size or 2 * nbin >= max_nbin:
            break
    lo = max(mode - max_size * lw, 0)
    up = min(mode + max_size * rw, h.size - 1)
    return h[lo:up + 1], v[lo:up + 1], vmean[lo:up + 1]


def moment_sdev(d):
    """MOMENT's SDEV, GDL's way: the mean, then the squares of the residuals added in float,
    over n - 1."""
    d = np.asarray(d, F4)
    m = idl.mean(d)
    r = (d - m).astype(F4)
    var = np.cumsum((r * r).astype(F4), dtype=F4)[-1] / F4(d.size - 1)
    return F4(np.sqrt(var))


def gauss_model(x, a, nterms):
    z = (x - a[1]) / a[2]
    out = a[0] * np.exp(-z * z / 2)
    if nterms > 3:
        out = out + a[3]
    if nterms > 4:
        out = out + a[4] * x
    if nterms > 5:
        out = out + a[5] * x * x
    return out


def gaussfit(x, y, nterms=3, start=None):
    """GAUSSFIT's model fitted by least squares -> (yfit, coefficients)."""
    from scipy.optimize import least_squares

    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    if start is None:
        k = int(np.argmax(y))
        half = y > y[k] / 2
        width = max((x[half].max() - x[half].min()) / 2.3548, np.diff(x).mean())
        start = [y[k], x[k], width]
    a0 = np.zeros(nterms)
    a0[:3] = start[:3]
    fit = least_squares(lambda a: gauss_model(x, a, nterms) - y, a0, method="lm",
                        xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=20000)
    a = fit.x
    return gauss_model(x, a, nterms).astype(F4), a.astype(F4)


@dataclass
class NoiseEstimate:
    mode: float
    std: float                   #: -1 when the fit did not settle
    h: np.ndarray
    v: np.ndarray
    vmean: np.ndarray
    hfit: np.ndarray
    coeff: np.ndarray


def gauss_noise_std(data, patch=3, point_frac=1, nosub=False, n_std=3, maxit=10, tol=1e-2,
                    nterms=3, hist_minsize=5, hist_maxsize=5) -> NoiseEstimate:
    """GAUSS_NOISE_STD: the standard deviation of the Gaussian noise -- the image minus its
    median in PATCH x PATCH (the stars and the smooth background out), the points beyond
    N_STD deviations dropped, the histogram binned (opt_histo) and a Gaussian fitted to it
    (with a constant, slope and curvature for NTERMS 4, 5, 6)."""
    p = max(patch, 3)
    d = np.asarray(data, F4)
    if not nosub:
        d = (d - search.median_filter(d, p)).astype(F4)
    if point_frac != 1:
        npoints = idl.iround(d.size / F4(point_frac))
        s = [F4(d.shape[1]), F4(d.shape[0])]
        nx = idl.iround(np.sqrt(s[0] / s[1] * npoints))
        ny = idl.iround(np.sqrt(s[1] / s[0] * npoints))
        from .arrays import sampling_grid

        xs = idl.iround(sampling_grid(nx, s[0] / F4(nx))[0])
        ys = idl.iround(sampling_grid(ny, s[1] / F4(ny))[0])
        d = d[np.ix_(ys, xs)]
    d_med = idl.median(d)
    std = moment_sdev(d - d_med)
    d = d[np.abs(d - d_med) < F4(n_std) * std]
    h, v, vmean = opt_histo(d, hist_minsize, hist_maxsize, replace=True)
    it = 0
    converging = False
    mode = v[int(np.argmax(h))]
    std = max(mode - v.min(), v.max() - mode)
    hfit = c = None
    while not converging and it < maxit:
        hfit, c = gaussfit(vmean, h, nterms=nterms)
        std0 = std
        mode = c[1]
        std = abs(c[2])
        converging = abs((std - std0) / std0) < tol
        it += 1
    if not converging:
        std = F4(-1)
    return NoiseEstimate(float(mode), float(std), h, v, vmean, hfit, c)


def photon_noise(data, el_per_adu, nexp=1, avg=False):
    """PHOTON_NOISE: the photon noise of each pixel, in ADU (data clipped at 0)."""
    norm = F4(1) / F4(nexp) if avg else F4(1)
    d = np.maximum(np.asarray(data, F4), F4(0))
    return np.sqrt(norm / F4(el_per_adu) * d).astype(F4)


def instr_noise(ron, dark, therm, sky, el_per_adu, nexp=1, avg=False):
    """INSTR_NOISE: the noise of the instrument (read-out, dark current, thermal background
    and sky, in electrons), in ADU."""
    norm = F4(1) / F4(nexp) if avg else F4(1)
    return F4(norm / F4(el_per_adu)
              * np.sqrt(F4(nexp) * (F4(ron) ** 2 + F4(dark) + F4(therm) + F4(sky))))
