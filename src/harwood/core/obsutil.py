"""IRAF's obsutil package, its small tasks: bitcount, findgain, shutcor and pairmass.

From iraf-community 2.18, noao/obsutil/src (t_bitcount.x, findgain.cl, shutcor.cl,
pairmass/t_pairmass.x) and pkg/utilities/t_polyfit.x with Bevington's REGRES. See
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math

import numpy as np


def bitcount(data: np.ndarray, leftzeroes: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """How many pixels have each bit at 0 and at 1, the lowest first. A negative number is
    in two's complement. Without leftzeroes, the zeros to the left of a pixel's highest 1
    are not counted.

    IRAF's own overflows with a negative pixel of a 32-bit image, whose lower bits it
    counts wrong."""
    kind = np.dtype(data.dtype)
    if kind.kind not in "iu":
        raise TypeError("image pixels aren't integers")
    bits = 8 * kind.itemsize
    values = np.asarray(data).astype(kind.newbyteorder("="), copy=False).ravel()
    values = values.view(np.dtype(f"u{kind.itemsize}"))
    zeros, ones = np.zeros(bits, np.int64), np.zeros(bits, np.int64)
    for bit in range(bits):
        on = (values >> values.dtype.type(bit)) & values.dtype.type(1)
        ones[bit] = np.count_nonzero(on)
        # What is left of the number from this bit up: with nothing, it is a leading zero.
        reach = values.size if leftzeroes else np.count_nonzero(
            values >> values.dtype.type(bit))
        zeros[bit] = reach - ones[bit]
    return zeros, ones


def gain_and_noise(flats, zeros, flat_noise: float, zero_noise: float) -> tuple[float, float]:
    """Janesick's: electrons per ADU from the levels of two flats and two biases and the
    scatter of their differences, and the read noise in electrons. To three places."""
    spread = flat_noise ** 2 - zero_noise ** 2
    if spread <= 0:
        raise ZeroDivisionError("the flats scatter no more than the biases")
    gain = (sum(flats) - sum(zeros)) / spread
    noise = gain * zero_noise / math.sqrt(2)
    return _three(gain), _three(noise)


def _three(value: float) -> float:
    return math.copysign(math.floor(abs(value) * 1000.0 + 0.5), value) / 1000.0


def line_fit(x, y):
    """REGRES with one term and no weights: (intercept, slope), their errors, and what
    polyfit says of the fit. None in place of a correlation or an F that is not defined."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = x.size
    dx, dy = x - x.mean(), y - y.mean()
    sxx = float((dx * dx).sum())
    if sxx == 0:
        raise ZeroDivisionError("every point has the same x")
    slope = float((dx * dy).sum()) / sxx
    intercept = float(y.mean() - slope * x.mean())
    fitted = intercept + slope * x
    chi = float(((y - fitted) ** 2).sum())
    variance = chi / (n - 2)
    errors = (math.sqrt(variance * (1.0 / n + float(x.mean()) ** 2 / sxx)),
              math.sqrt(variance / sxx))
    total = float((dy * dy).sum())
    share = 1.0 - chi / total if total else 0.0
    ftest = share / ((1.0 - share) / (n - 2)) if share < 1.0 else None
    return {"coefficients": (intercept, slope), "errors": errors, "chisqr": variance,
            "ftest": ftest, "correlation": math.sqrt(max(share, 0.0)),
            "scatter": math.sqrt(chi / (n - 1)), "fitted": fitted}


def shutter(fit) -> tuple[float, float]:
    """The shutter's correction, the exposure at which the line reaches zero light with its
    sign changed, and its error."""
    (a, b), (sa, sb) = fit["coefficients"], fit["errors"]
    value = a / b
    # |a/b| sqrt((sa/a)^2 + (sb/b)^2), written so that a = 0 is no division by zero.
    return value, math.sqrt(sa ** 2 + (value * sb) ** 2) / abs(b)


def airmass_curve(ra: float, dec: float, epoch: float | None, year: int, month: int,
                  day: int, site, timesys: str, resolution: float):
    """t_pairmass: the times of one UT day and the airmass at each, as (time, airmass) of
    three days running, in order of time. The time is UT, standard or sidereal."""
    from . import asttools

    noon = asttools.date_to_epoch(year, month, day, 12.0)
    ra1, dec1 = asttools.precess(ra, dec, epoch, noon)
    times, masses = [], []
    for step in range(int(math.floor(24 * resolution + 0.5)) + 1):
        ut = step / resolution
        moment = asttools.date_to_epoch(year, month, day, ut)
        st = asttools.mst(asttools.julday(moment), -site.longitude)
        if timesys == "universal":
            time = ut
        elif timesys == "standard":
            time = ut - site.timezone + (24 if ut < site.timezone else 0)
        else:
            time = st
        times.append(np.float32(time))
        masses.append(np.float32(asttools.airmassx(st - ra1, dec1, site.latitude)))
    base, mass = np.array(times, np.float32), np.array(masses, np.float32)
    every = np.concatenate([base, base - np.float32(24), base + np.float32(24)])
    order = np.argsort(every, kind="stable")
    return every[order], np.concatenate([mass, mass, mass])[order]
