"""Cosmic rays against a local prediction: crmedian, craverage, crgrow and the ring median
of crnebula, as IRAF 2.18 runs them.

From iraf-community 2.18: noao/imred/crutil/src/{t_crmedian,t_craverage,t_crgrow}.x and
pkg/images/imfilter/src/{rmedian,med_utils}.x. Everything is single precision, and sums are
made in IRAF's order.

What follows from the code, and not from the manual:

* the images are read in pieces of about 500 000 pixels, and the squares in which the sigma is
  measured start again at each piece. They are the same here;
* the last lines of a piece, when they do not make a square, have the sigma of the one before.
  So has a square that ends on the last line of all;
* craverage's `average` is the average minus the background, and its nrej stops at half the
  box, rounded down, minus one;
* crgrow writes over other mask values it reaches, not only over the zeros.

What IRAF gets wrong is right here, unless `as_iraf` is asked: with an input mask, craverage
looks at the mask of the first pixel of the line for all the pixels of the background under the
box; and a mask with no more lines than the radius does not grow. An image smaller than the
sigma's square takes its sigma from memory nobody wrote: here it is the whole image's.
"""

from __future__ import annotations

import numpy as np

from .jit import jit

f32 = np.float32
MAXBUF = 500_000
PLSIG, PHSIG = f32(15.87), f32(84.13)
INDEF = f32(1.6e38)
MAX_REAL = float(np.finfo(f32).max)


@jit
def _nint(x):
    return int(x + 0.5) if x >= 0 else int(x - 0.5)


@jit
def _median(a, n):
    """amedr: the lower middle value; of two, the first as they came."""
    if n <= 2:
        return a[0]
    return np.partition(a[:n], (n + 1) // 2 - 1)[(n + 1) // 2 - 1]


@jit
def _percentile_sigma(a, n, low, high):
    a = np.sort(a[:n])
    lo = _nint(np.float32(np.float32(low * np.float32(n)) / np.float32(100.0)
                          - np.float32(1.0)))
    hi = _nint(np.float32(np.float32(high * np.float32(n)) / np.float32(100.0)
                          - np.float32(1.0)))
    return np.float32((a[max(hi, 0)] - a[max(lo, 0)]) / np.float32(2.0))


def pieces(shape, border: int) -> list[tuple[int, int]]:
    """The lines [first, last) of each piece IRAF works on; `border` is the box's lines."""
    nl, nc = shape
    step = max(1, MAXBUF // nc - border)
    return [(first, min(nl, first + step)) for first in range(0, nl, step)]


@jit
def _box_medians(data, ncmed, nlmed):
    nl, nc = data.shape
    out = np.empty((nl, nc), np.float32)
    work = np.empty(ncmed * nlmed, np.float32)
    for i in range(nl):
        top = max(0, min(nl - 1, i + nlmed // 2) - nlmed + 1)
        for j in range(nc):
            left = max(0, min(nc - 1, j + ncmed // 2) - ncmed + 1)
            n = 0
            for y in range(top, top + nlmed):
                for x in range(left, left + ncmed):
                    work[n] = data[y, x]
                    n += 1
            out[i, j] = _median(work, n)
    return out


def box_median(data, ncmed: int, nlmed: int) -> np.ndarray:
    """crmedian's moving median: near an edge the box stops at it and keeps its size."""
    return _box_medians(np.asarray(data, f32), ncmed, nlmed)


def model_sigma(level, var0: float, var1: float, var2: float) -> np.ndarray:
    """The noise model, from the predicted value: sqrt(var0 + var1*data + var2*data**2)."""
    level = np.asarray(level, f32)
    var0, var1, var2 = f32(var0), f32(var1), f32(var2)
    level = np.maximum(f32(0), level)
    with np.errstate(over="ignore"):
        total = np.full(level.shape, var0, f32)
        if var1 != 0:
            total = total + var1 * level
        if var2 != 0:
            total = total + var2 * (level * level)
        return np.sqrt(total)


@jit
def _block_sigmas(data, mask, first, last, end, nc_box, nl_box, low, high, row, out):
    """One piece. `row` is the last line's sigmas, kept between pieces; `end` is the end of
    the lines the piece has read."""
    nc = data.shape[1]
    work = np.empty(nc_box * nl_box, np.float32)
    sigma = np.float32(1.6e38)
    for i in range(first, last):
        if (i - first) % nl_box == 0 and (i + nl_box < end or i == 0):
            j = 0
            while j + nc_box <= nc:
                n = 0
                for y in range(i, i + nl_box):
                    for x in range(j, j + nc_box):
                        if mask[y, x] == 0:
                            work[n] = data[y, x]
                            n += 1
                if n > 10 or (n > 0 and n == nc_box * nl_box):
                    sigma = _percentile_sigma(work, n, low, high)
                else:
                    sigma = np.float32(1.6e38)
                row[j:j + nc_box] = sigma
                j += nc_box
            row[j:] = sigma
        out[i] = row


def block_sigma(data, nc_box: int, nl_box: int, border: int, mask=None) -> np.ndarray:
    """The sigma of each square of pixels, half the distance between the 15.87 and 84.13 per
    cent points; INDEF where the mask leaves ten pixels or fewer."""
    data = np.asarray(data, f32)
    nl, nc = data.shape
    mask = np.zeros(data.shape, np.int32) if mask is None else np.asarray(mask, np.int32)
    nc_box, nl_box = min(nc_box, nc), min(nl_box, nl)
    out, row = np.empty(data.shape, f32), np.full(nc, INDEF, f32)
    for first, last in pieces(data.shape, border):
        end = min(nl, last + border // 2)
        _block_sigmas(data, mask, first, last, end, nc_box, nl_box, PLSIG, PHSIG, row, out)
    return out


def outside(data, centre, sigma, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    """The pixels below and above the limits, `low` and `high` sigmas from the centre."""
    data, centre, sigma = (np.asarray(a, f32) for a in (data, centre, sigma))
    return data < centre - f32(low) * sigma, data > centre + f32(high) * sigma


def residual(data, centre, sigma) -> np.ndarray:
    data, centre, sigma = (np.asarray(a, f32) for a in (data, centre, sigma))
    diff = data - centre
    good = sigma > 0
    return np.where(good, diff / np.where(good, sigma, f32(1)),
                    np.where(diff < 0, f32(-MAX_REAL), f32(MAX_REAL))).astype(f32)


def crmedian(data, ncmed: int = 5, nlmed: int = 5, ncsig: int = 25, nlsig: int = 25,
             var0: float = 0.0, var1: float = 0.0, var2: float = 0.0,
             ) -> tuple[np.ndarray, np.ndarray]:
    """The median and the sigma at each pixel."""
    median = box_median(data, ncmed, nlmed)
    if var0 or var1 or var2:
        return median, model_sigma(median, var0, var1, var2)
    return median, block_sigma(data, ncsig, nlsig, nlmed)


# ------------------------------------------------------------ craverage

@jit
def _average(a, n, nrej):
    """cravg: the mean without the nrej highest, added up in IRAF's order."""
    total = np.float32(0.0)
    if nrej == 0:
        for i in range(n):
            total = np.float32(total + a[i])
    elif nrej == 1:
        top = a[0]
        for i in range(1, n):
            if a[i] > top:
                total = np.float32(total + top)
                top = a[i]
            else:
                total = np.float32(total + a[i])
    elif nrej == 2:
        second, top = min(a[0], a[1]), max(a[0], a[1])
        for i in range(2, n):
            value = a[i]
            if value > second:
                total = np.float32(total + second)
                if value > top:
                    second, top = top, value
                else:
                    second = value
            else:
                total = np.float32(total + value)
    else:
        ordered = np.sort(a[:n])
        for i in range(n - nrej):
            total = np.float32(total + ordered[i])
    return np.float32(total / np.float32(n - nrej))


@jit
def _averages(data, mask, navg, nrej, nbkg, as_iraf):
    nl, nc = data.shape
    side = 2 * (navg + nbkg) + 1
    average = np.empty((nl, nc), np.float32)
    ground = np.empty((nl, nc), np.float32)
    inner, outer = np.empty(side * side, np.float32), np.empty(side * side, np.float32)
    for y in range(nl):
        l1, l2 = max(0, y - navg - nbkg), max(0, y - navg)
        l3, l4 = min(nl - 1, y + navg), min(nl - 1, y + navg + nbkg)
        for x in range(nc):
            c1, c2 = max(0, x - navg - nbkg), max(0, x - navg)
            c3, c4 = min(nc - 1, x + navg), min(nc - 1, x + navg + nbkg)
            n1 = n2 = 0
            for j in range(l1, l4 + 1):
                for i in range(c1, c4 + 1):
                    if mask[j, c1 if as_iraf and j > l3 else i] != 0:
                        continue
                    if l2 <= j <= l3 and c2 <= i <= c3:
                        if j != y or i != x:
                            inner[n1] = data[j, i]
                            n1 += 1
                    else:
                        outer[n2] = data[j, i]
                        n2 += 1
            average[y, x] = _average(inner, n1, nrej) if n1 > nrej else np.float32(1.6e38)
            ground[y, x] = _median(outer, n2) if n2 > 0 else np.float32(1.6e38)
    return average, ground


def half_box(navg: int, nrej: int) -> tuple[int, int]:
    """The half-size of the box, and the pixels rejected from it as IRAF limits them."""
    half = max(1, navg // 2)
    return half, min(nrej, half - 1)


def craverage(data, mask=None, navg: int = 5, nrej: int = 0, nbkg: int = 5, nsig: int = 25,
              var0: float = 0.0, var1: float = 0.0, var2: float = 0.0, as_iraf: bool = False,
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The average around each pixel, the background around that and the sigma; INDEF where
    the mask leaves nothing to measure them with."""
    data = np.asarray(data, f32)
    held = np.zeros(data.shape, np.int32) if mask is None else np.asarray(mask, np.int32)
    half, nrej = half_box(navg, nrej)
    average, ground = _averages(data, held, half, nrej, nbkg, as_iraf)
    if var0 or var1 or var2:
        sigma = np.where(average == INDEF, INDEF, model_sigma(
            np.where(average == INDEF, f32(0), average), var0, var1, var2))
    else:
        sigma = block_sigma(data, nsig, nsig, 2 * (half + nbkg) + 1, held)
    return average, ground, sigma


def judge(data, average, ground, sigma, mask, navg: int, lcrsig: float, hcrsig: float,
          lobjsig: float, hobjsig: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pixels of objects, and outside them those below and those above the average."""
    half = max(1, navg // 2)
    root = np.sqrt(f32((2 * half + 1) ** 2 - 1))
    known = (average != INDEF) & (ground != INDEF) & (sigma != INDEF)
    if mask is not None:
        known &= np.asarray(mask) == 0
    held = np.where(known, sigma, f32(0))
    low, high = outside(average, ground, held, f32(f32(lobjsig) / root),
                        f32(f32(hobjsig) / root))
    objects = known & (low | high)
    low, high = outside(data, average, held, lcrsig, hcrsig)
    return objects, known & ~objects & low, known & ~objects & high


# --------------------------------------------------------------- crgrow

@jit
def _grow(mask, reach, radius2, inval, every):
    nl, nc = mask.shape
    grown = np.zeros((nl, nc), np.int32)
    for j in range(nl):
        for i in range(nc):
            value = mask[j, i]
            if value == 0 or not (every or value == inval):
                continue
            for y in range(max(0, j - reach), min(nl, j + reach + 1)):
                for x in range(max(0, i - reach), min(nc, i + reach + 1)):
                    if np.float32((x - i) ** 2 + (y - j) ** 2) <= radius2:
                        grown[y, x] = value
    return grown


def grow(mask, radius: float, inval: int | None = None, outval: int | None = None,
         as_iraf: bool = False) -> np.ndarray:
    """A mask with the values `inval` (any but 0) spread to the pixels within `radius`."""
    mask = np.asarray(mask, np.int32)
    if radius < 1 or inval == 0:
        return mask.copy()
    plane = mask.reshape(1, -1) if mask.ndim == 1 else mask
    if as_iraf and plane.shape[0] <= int(radius):
        return mask.copy()
    grown = _grow(plane, int(radius), f32(f32(radius) * f32(radius)), inval or 0,
                  inval is None)
    out = np.where(grown != 0, grown if outval is None else outval, plane)
    return out.reshape(mask.shape).astype(np.int32)


# -------------------------------------------------------- the ring median

def _ellipse(sigma: float, ratio: float, theta: float):
    """med_ell_gauss: the ellipse a x**2 + b x y + c y**2, its level and the kernel's size."""
    if sigma <= 0:
        return f32(0), f32(0), f32(0), f32(0), 0, 0
    sigma, ratio = f32(sigma), f32(ratio)
    angle = f32(f32(theta) / f32(57.295779513082320877))
    sx2, sy2 = f32(sigma * sigma), f32((ratio * sigma) * (ratio * sigma))
    cost, sint, one = f32(np.cos(angle)), f32(np.sin(angle)), f32(1)
    if ratio == 0:
        flat = abs(theta - 90.0) > 1e-4
        a, c = (one / sx2, f32(0)) if flat else (f32(0), one / sx2)
        b, f = f32(0), f32(0.5)
        nx = int(f32(2) * sigma * abs(cost) + one)
        ny = int(f32(2) * sigma * abs(sint) + one)
    else:
        a = cost * cost / sx2 + sint * sint / sy2
        b = f32(2) * (one / sx2 - one / sy2) * cost * sint
        c = sint * sint / sx2 + cost * cost / sy2
        disc = b * b - f32(4) * a * c
        f = f32(0.5)
        nx = int(f32(2) * np.sqrt(f32(-8) * c * f / disc) + one)
        ny = int(f32(2) * np.sqrt(f32(-8) * a * f / disc) + one)
    return a, b, c, f, nx + (nx % 2 == 0), ny + (ny % 2 == 0)


def ring(inner: float, outer: float, ratio: float = 1.0, theta: float = 0.0) -> np.ndarray:
    """The pixels of the ring, True in a small image of them."""
    a1, b1, c1, f1, _, _ = _ellipse(inner, ratio, theta)
    a2, b2, c2, f2, nx, ny = _ellipse(outer, ratio, theta)
    y, x = np.mgrid[:ny, :nx]
    x, y = (x - nx // 2).astype(f32), (y - ny // 2).astype(f32)
    k1 = f32(0.5) * (a1 * (x * x) + c1 * (y * y) + b1 * x * y)
    k2 = f32(0.5) * (a2 * (x * x) + c2 * (y * y) + b2 * x * y)
    return (k1 >= f1) & (k2 <= f2)


@jit
def _ring_medians(data, dx, dy, reach_x, reach_y, nl, nc):
    out = np.empty((nl, nc), np.float32)
    work = np.empty(len(dx), np.float32)
    middle = (len(dx) + 1) // 2 - 1
    for i in range(nl):
        for j in range(nc):
            for k in range(len(dx)):
                work[k] = data[i + reach_y + dy[k], j + reach_x + dx[k]]
            out[i, j] = np.partition(work, middle)[middle]
    return out


def ring_median(data, inner: float, outer: float) -> np.ndarray:
    """rmedian of a circular ring, the image going round at its edges (boundary wrap)."""
    data = np.asarray(data, f32)
    kernel = ring(inner, outer)
    ry, rx = kernel.shape[0] // 2, kernel.shape[1] // 2
    dy, dx = np.nonzero(kernel)
    around = np.pad(data, ((ry, ry), (rx, rx)), mode="wrap")
    return _ring_medians(around, dx - rx, dy - ry, rx, ry, *data.shape)


def nebula(data, var0: float = 1.0, var1: float = 0.0, var2: float = 0.0,
           mbox: int = 5, rin: float = 1.5, rout: float = 6.0):
    """crnebula's images: the median, the sigma, the residual of the pixel from the median and
    the one of the median from the ring's, both in sigmas."""
    median, sigma = crmedian(data, mbox, mbox, 25, 25, var0, var1, var2)
    around = ring_median(data, rin, rout)
    good = sigma != 0
    fine = np.where(good, (median - around) / np.where(good, sigma, f32(1)), f32(0))
    return median, sigma, residual(data, median, sigma), fine.astype(f32)
