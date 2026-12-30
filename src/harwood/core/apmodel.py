"""What apextract does with a spectrum's model: apfit, apnormalize, apflatten, apmask, apnoise.

ap_extract has the spectrum and, with variance weights, the profile across the slit;
their product is the frame as it would be without noise or pixel-to-pixel differences.
From iraf-community 2.18's noao/twodspec/apextract/apfit.x, apmask.x and apnoise.x, in
single precision. Frames are [dispersion, aperture axis], as apextract.frame gives them.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import icfit
from .apextract import nint

f32 = np.float32


def covered(ap, lines: int, npts: int, grow: float = 0.0) -> list[tuple[int, int] | None]:
    """The first and last pixel of an aperture on each line, None where it is off the
    frame; `grow` more to each side."""
    low = f32(f32(ap.centre) + f32(ap.low))
    high = f32(f32(ap.centre) + f32(ap.high))
    if grow:
        low, high = f32(low - f32(grow)), f32(high + f32(grow))
    out: list[tuple[int, int] | None] = []
    for line in range(1, lines + 1):
        s = f32(ap.trace.at(line))
        first, last = max(1, nint(f32(low + s))), min(npts, nint(f32(high + s)))
        out.append((first, last) if first <= last else None)
    return out


def mask(apertures, lines: int, npts: int, buffer: float = 0.0) -> np.ndarray:
    """ap_mask: the pixels in any aperture, or `buffer` from one."""
    inside = np.zeros((lines, npts), dtype=bool)
    for ap in apertures:
        for i, span in enumerate(covered(ap, lines, npts, buffer)):
            if span:
                inside[i, span[0] - 1:span[1]] = True
    return inside


def _model(ap, result, lines: int, npts: int):
    """Line by line: the row, its slice of the frame, and the profile and sky there."""
    profile, xs, sky = result.model
    for i, span in enumerate(covered(ap, lines, npts)):
        if span is None:
            continue
        at = slice(span[0] - int(xs[i]), span[1] - int(xs[i]) + 1)
        yield (i, slice(span[0] - 1, span[1]), None if profile is None else profile[i, at],
               None if sky is None else sky[i, at])


def fitted(apertures, results, shape, gain: float = 1.0) -> np.ndarray:
    """ap_lfit, ap_cfit: the model, and zero outside the apertures."""
    out = np.zeros(shape, dtype=f32)
    for ap, result in zip(apertures, results, strict=True):
        for i, at, profile, _ in _model(ap, result, *shape):
            out[i, at] = f32(result.spec[i]) * profile / f32(gain)
    return out


def difference(frame, apertures, results, gain: float = 1.0) -> np.ndarray:
    """ap_ldiff, ap_cdiff: the frame less the model in the apertures, as it is outside."""
    data = np.asarray(frame, dtype=f32)
    out = data.copy()
    scaled = data * f32(gain)
    for ap, result in zip(apertures, results, strict=True):
        for i, at, profile, _ in _model(ap, result, *data.shape):
            out[i, at] = (scaled[i, at] - f32(result.spec[i]) * profile) / f32(gain)
    return out


def ratio(frame, apertures, results, spectra, gain: float = 1.0,
          threshold: float | None = 10.0) -> np.ndarray:
    """ap_lflat, ap_cflat: the frame over its model and sky, 1 outside the apertures and
    where the model is not above the threshold (electrons). `spectra` are the results' own
    for apfit's ratio, and smooth fits of them for apflatten."""
    data = np.asarray(frame, dtype=f32) * f32(gain)
    least = max(f32(0), f32(0 if threshold is None else threshold))
    out = np.ones(data.shape, dtype=f32)
    for ap, result, spec in zip(apertures, results, spectra, strict=True):
        for i, at, profile, sky in _model(ap, result, *data.shape):
            model = f32(spec[i]) * profile
            if sky is not None:
                model = model + sky
            good = model > least
            row = np.ones(model.size, dtype=f32)
            row[good] = data[i, at][good] / model[good]
            out[i, at] = row
    return out


def smooth(spec, fitspec: icfit.FitSpec) -> icfit.Fit:
    """ap_fitspec: a smooth curve through a spectrum."""
    y = np.asarray(spec, dtype=float)
    return icfit.fit(np.arange(1.0, y.size + 1), y, fitspec, xrange=(1.0, float(y.size)))


def _centre_scale(data, ap, spec, gain) -> f32 | None:
    """cennorm: the mean of the spectrum over that of the frame along the trace."""
    lines, npts = data.shape
    total, n = f32(0), 0
    for i in range(lines):
        s = f32(f32(ap.centre) + f32(ap.trace.at(i + 1)))
        first, last = max(1, int(s)), min(npts, int(f32(s + f32(1))))
        if first > last:
            continue
        if first == last:
            total = f32(total + data[i, first - 1])
        else:
            total = f32(f32(total + f32(f32(f32(last) - s) * data[i, first - 1]))
                        + f32(f32(s - f32(first)) * data[i, first]))
        n += 1
    if not n:
        return None
    mean = f32(np.add.accumulate(np.asarray(spec, dtype=f32))[-1] / f32(spec.size))
    return f32(mean / f32(f32(total / f32(n)) / f32(gain)))


def levels(frame, apertures, spectra, gain: float = 1.0, cennorm: bool = False,
           threshold: float | None = 10.0) -> list[np.ndarray]:
    """What ap_lnorm and ap_cnorm divide each line of an aperture by: its smooth spectrum
    for a pixel of its width, or for the pixel at its centre, and no less than threshold."""
    data = np.asarray(frame, dtype=f32) * f32(gain)
    out = []
    for ap, spec in zip(apertures, spectra, strict=True):
        width = f32(f32(f32(ap.centre) + f32(ap.high)) - f32(f32(ap.centre) + f32(ap.low)))
        spec = np.asarray(spec, dtype=f32) / width
        if cennorm:
            scale = _centre_scale(data, ap, spec, gain)
            if scale is not None:
                spec = spec / scale
        out.append(spec if threshold is None else np.maximum(spec, f32(threshold)))
    return out


def normalized(frame, apertures, divisors, gain: float = 1.0,
               columns: bool = False) -> np.ndarray:
    """ap_lnorm, ap_cnorm: each aperture over its levels, 1 outside. `columns` is the order
    of the divisions when the dispersion runs along the image's lines, which moves the last
    digit."""
    data = np.asarray(frame, dtype=f32) * f32(gain)
    out = np.ones(data.shape, dtype=f32)
    for ap, spec in zip(apertures, divisors, strict=True):
        for i, span in enumerate(covered(ap, *data.shape)):
            if span is None:
                continue
            at = slice(span[0] - 1, span[1])
            out[i, at] = (data[i, at] / spec[i] / f32(gain) if columns else
                          data[i, at] / f32(spec[i] * f32(gain)))
    return out


@dataclass
class Noise:
    """The scatter about the model in bins of the model's counts."""

    value: np.ndarray       # the middle of each bin, counts
    sigma: np.ndarray       # the scatter there; 0 with ten pixels or fewer
    error: np.ndarray       # and its uncertainty
    pixels: np.ndarray


def noise(frame, apertures, results, dmin: float, dmax: float, nbins: int,
          gain: float = 1.0, as_iraf: bool = False) -> Noise:
    """ap_noise, and the sums ap_output finishes.

    IRAF takes the sky under each pixel from a few pixels before it, the first from the
    line before, and its error bar is not the scatter's: it takes sigma squared where the
    fourth moment needs sigma to the fourth, and the root of the error of the square.
    `as_iraf` does both, for the tests."""
    data = np.asarray(frame, dtype=f32) * f32(gain)
    dmin, dmax = sorted((f32(dmin), f32(dmax)))
    step = f32(f32(dmax - dmin) / f32(nbins))
    sum2, sum4 = np.zeros(nbins, dtype=f32), np.zeros(nbins, dtype=f32)
    pixels = np.zeros(nbins, dtype=np.int64)
    for ap, result in zip(apertures, results, strict=True):
        for i, at, profile, sky in _model(ap, result, *data.shape):
            model = f32(result.spec[i]) * profile
            if sky is not None:
                if as_iraf:
                    whole = result.model[2]
                    from_ = i * whole.shape[1] - 1
                    sky = whole.ravel()[np.maximum(from_ + np.arange(model.size), 0)]
                model = model + sky
            model = model / f32(gain)
            off = (data[i, at] / f32(gain) - model).astype(f32)
            keep = (model >= dmin) & (model < dmax)
            which = np.minimum(((model[keep] - dmin) / step).astype(int), nbins - 1)
            square = off[keep] * off[keep]
            np.add.at(sum2, which, square)
            np.add.at(sum4, which, square * square)
            np.add.at(pixels, which, 1)
    enough = pixels > 10
    n = np.where(enough, pixels, 11).astype(f32)
    sigma = np.sqrt(sum2 / (n - f32(1)))
    if as_iraf:
        error = np.sqrt(np.sqrt(np.maximum(f32(0), sum4 / n - sigma ** 2) / n))
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            error = np.where(sigma > 0, np.sqrt(np.maximum(0, sum4 / n - sigma ** 4) / n)
                             / (2 * sigma), 0)
    middle = dmin + step / f32(2) + np.arange(nbins, dtype=f32) * step
    return Noise(middle, np.where(enough, sigma, 0), np.where(enough, error, 0), pixels)


def expected(value, gain: float, readnoise: float) -> np.ndarray:
    """The scatter a detector should show, in counts, at each level of counts."""
    value = np.asarray(value, dtype=float)
    return np.sqrt(np.maximum((readnoise / gain) ** 2 + value / gain, 0))
