"""The arithmetic of rskysub: a running sky from the exposures around each one.

From iraf-community 2.18: pkg/proto/masks/{rsstats.x,rsmean.x,rsmmean.x,rsreject.x}. The sums
are in single precision and in IRAF's order, as its pixels are. See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import numpy as np

from .jit import jit

f32 = np.float32
#: Lines of the stack held at a time when pixels are rejected.
STRIP = 256


def window(number: int, count: int, ncombine: int, nmin: int) -> tuple[int, int]:
    """The first and last exposure, from 1, of those whose sky image `number` gets, itself
    among them: ncombine around it, and near the ends as many on the side that has fewer."""
    low = ncombine // 2
    high = ncombine - low
    if number - low < 1:
        return 1, min(count, max(2 * number - 1, nmin + 1))
    if number + high > count:
        return max(1, min(2 * number - count, count - nmin)), count
    return number - low, number + high


@jit
def _sums(values, low, high):
    n, total, square = 0, 0.0, 0.0
    for v in values:
        if low <= v <= high:
            d = float(v)
            n += 1
            total += d
            square += d * d
    return n, total, square


def median(values, lower, upper, maxiter: int, lnsigrej, unsigrej, binwidth: float):
    """rs_med, rs_mmed: imstatistics's midpt after clipping, and the limits the clipping came
    to; None for a median that is not defined."""
    from ..tasks.imutil import MAX_REAL, imstat

    x = np.ascontiguousarray(values, dtype=np.float32).ravel()
    x = x[np.isfinite(x)]
    if lnsigrej is None and unsigrej is None:
        maxiter = 0
    low, high, previous = lower, upper, None
    for turn in range(maxiter + 1):
        used = low, high
        if turn == maxiter:
            break
        n, total, square = _sums(x, f32(-MAX_REAL if low is None else low),
                                 f32(MAX_REAL if high is None else high))
        if n < 2:
            break
        mean = total / n
        var = (square - total * mean) / (n - 1)
        sigma = f32(np.sqrt(var)) if var > 0 else f32(0)
        mean = f32(mean)
        low = float(mean - f32(lnsigrej) * sigma) if (lnsigrej or 0) > 0 else -MAX_REAL
        high = float(mean + f32(unsigrej) * sigma) if (unsigrej or 0) > 0 else MAX_REAL
        if turn > 0 and n == previous:
            break
        previous = n
    found = imstat(x, ("midpt",), used[0], used[1], binwidth=binwidth)["midpt"]
    return (float(found) if np.isfinite(found) else None), (low, high)


# ------------------------------------------------------------- rejection

@jit
def _swap(a, i, j):
    a[i], a[j] = a[j], a[i]


@jit
def _least(a, n):
    k = 0
    for j in range(1, n):
        if a[j] < a[k]:
            k = j
    return k


@jit
def _most(a, n):
    k = 0
    for j in range(1, n):
        if a[j] > a[k]:
            k = j
    return k


@jit
def _kept(a, n, nlow, nhigh):
    """rs_rejr: the sum of what is left of n values without the nlow lowest and nhigh highest.
    The way they are thrown out sets the order of the sum, and so its last bit."""
    accept = n - nlow - nhigh
    pairs = min(nlow, nhigh)
    left = n
    first = 0
    if accept == n:
        pass
    elif accept == 1:
        return np.sort(a[:n])[nlow]
    elif pairs + accept < 1.46 * pairs + (nlow + nhigh - 2 * pairs):
        if nlow < nhigh:
            for _ in range(nlow + accept):
                _swap(a, _least(a, left), left - 1)
                left -= 1
            first = nhigh
        else:
            for _ in range(nhigh + accept):
                _swap(a, _most(a, left), left - 1)
                left -= 1
            first = nlow
    else:
        for _ in range(pairs):
            most, least = _most(a, left), _least(a, left)
            _swap(a, left - 1, most)
            _swap(a, left - 2, most if least == left - 1 else least)
            left -= 2
        for _ in range(nlow - pairs):
            _swap(a, _least(a, left), left - 1)
            left -= 1
        for _ in range(nhigh - pairs):
            _swap(a, _most(a, left), left - 1)
            left -= 1
    total = a[first]
    for j in range(first + 1, first + accept):
        total = np.float32(total + a[j])
    return total


@jit
def _combine(stack, nlow, nhigh, out):
    n = stack.shape[0]
    accept = n - nlow - nhigh
    a = np.empty(n, np.float32)
    for i in range(stack.shape[1]):
        for j in range(n):
            a[j] = stack[j, i]
        total = _kept(a, n, nlow, nhigh)
        out[i] = np.float32(total / np.float32(accept)) if accept > 1 else total


@jit
def _kept_of(a, n, nlow, nhigh):
    """rs_mmrejr: the same for the pixels of a masked stack, thrown out in another order."""
    pairs = min(nlow, nhigh)
    for _ in range(pairs):
        d1 = d2 = most = least = a[0]
        jmax = jmin = 0
        for j in range(1, n):
            d2 = d1
            d1 = a[j]
            if d1 > most:
                most, jmax = d1, j
            elif d1 < least:
                least, jmin = d1, j
        j = n - 2
        if jmax < j:
            a[jmax] = d2 if jmin != j else d1
        if jmin < j:
            a[jmin] = d1 if jmax != n - 1 else d2
        n -= 2
    for _ in range(nlow - pairs):
        a[_least(a, n)] = a[n - 1]
        n -= 1
    for _ in range(nhigh - pairs):
        a[_most(a, n)] = a[n - 1]
        n -= 1
    total = a[0]
    for j in range(1, n):
        total = np.float32(total + a[j])
    return total, n


@jit
def _combine_masked(stack, good, flow, fhigh, middle, out, count):
    a = np.empty(stack.shape[0], np.float32)
    for i in range(stack.shape[1]):
        n = 0
        for j in range(stack.shape[0]):
            if good[j, i]:
                a[n] = stack[j, i]
                n += 1
        if middle:
            nlow = nhigh = (n - 1) // 2 if n > 0 else 0
        else:
            nlow = int(np.float32(np.float32(flow * np.float32(n)) + np.float32(0.001)))
            nhigh = int(np.float32(np.float32(fhigh * np.float32(n)) + np.float32(0.001)))
        if n - nlow - nhigh <= 0:
            out[i], count[i] = 0, 0
            continue
        total, n = _kept_of(a, n, nlow, nhigh)
        out[i] = np.float32(total / np.float32(n)) if n > 1 else total
        count[i] = n


def rejected(frames, nlow: int, nhigh: int, middle: bool):
    """The mean of the exposures, scaled, without the lowest and highest at each pixel, or
    their median; and how many it is of, None with no masks."""
    n = len(frames)
    masked = frames[0].good is not None
    if middle:
        nlow = nhigh = (n - 1) // 2
    shape = frames[0].data.shape
    out = np.empty(shape, f32)
    count = np.empty(shape, np.int64) if masked else None
    for top in range(0, shape[0], STRIP):
        rows = slice(top, top + STRIP)
        stack = np.stack([(f.data[rows] * f.scale).ravel() for f in frames])
        part = np.empty(stack.shape[1], f32)
        if masked:
            good = np.stack([f.good[rows].ravel() for f in frames])
            many = np.empty(stack.shape[1], np.int64)
            _combine_masked(stack, good, f32(nlow) / f32(n), f32(nhigh) / f32(n), middle, part,
                            many)
            count[rows] = many.reshape(count[rows].shape)
        else:
            _combine(stack, nlow, nhigh, part)
        out[rows] = part.reshape(out[rows].shape)
    return out, count


class Running:
    """The sum of the exposures of the window, and of how many at each pixel, kept from one
    image to the next: those that leave are taken from it, and those that enter added."""

    def __init__(self):
        self.span = None

    def move(self, start: int, finish: int, frame) -> None:
        if self.span is None or start > self.span[1] or start < self.span[0] \
                or finish < self.span[1]:
            first = frame(start)
            self.total = np.zeros(first.data.shape, f32)
            self.count = None if first.good is None else np.zeros(first.data.shape, np.int64)
            for k in range(start, finish + 1):
                self._add(frame(k), 1)
        else:
            for k in range(self.span[0], start):
                self._add(frame(k), -1)
            for k in range(self.span[1] + 1, finish + 1):
                self._add(frame(k), 1)
        self.span = start, finish

    def _add(self, frame, sign: int) -> None:
        part = frame.data * frame.scale
        if self.count is not None:
            part = np.where(frame.good, part, f32(0))
            self.count += sign * frame.good
        self.total = self.total + part if sign > 0 else self.total - part


def ratio(data, sky, defined=None):
    """The image over its sky, which is flat, and the image where there is no sky."""
    ok = sky != 0 if defined is None else defined & (sky != 0)
    return np.divide(data, sky, out=data.copy(), where=ok)
