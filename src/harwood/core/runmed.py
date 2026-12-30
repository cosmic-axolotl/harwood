"""runmed without the task: the running median along a list of images, images/imfilter/src/
runmed.x with xtools' rmmed.x, rmsorted.x, xtsample.gx and xtstat.gx.

At each pixel, the values of `window` consecutive images, sorted: the ones masked, and the
output's own image with `exclude`, left out; those over median + nclip x (median - lowest)
too; and of what is left the middle ones averaged, two or `navg` at most.

IRAF does otherwise in four places; `as_iraf` does as it does in the first three:

* with nothing masked or excluded, `navg` is used in the images near the ends of the list
  only, and the rest are a plain median;
* when the median is the lowest value the clipping takes everything, and the result is the
  blank value or what is in memory before the pixels. Here the values equal to it stay;
* the short storage rounds a negative value up, -1.3 to 0, and again at each image read;
* the mode of an image with no pixels over median + 2 sigma is never set. Here it is found.
"""

from __future__ import annotations

import numpy as np

from .jit import jit

f32 = np.float32


@jit
def _filter(stack, bad, skip, nclip, navg, blank, plain, as_iraf):
    """The value of each pixel over the images, and how many were averaged for it."""
    images, size = stack.shape
    out = np.empty(size, np.float32)
    used = np.zeros(size, np.int16)
    good = np.empty(images, np.float32)
    two = np.float32(2)
    for p in range(size):
        n = 0
        masked = False
        for k in range(images):
            if bad[k, p]:
                masked = True
            elif k != skip:
                value = stack[k, p]
                i = n
                while i > 0 and good[i - 1] > value:
                    good[i] = good[i - 1]
                    i -= 1
                good[i] = value
                n += 1
        simple = as_iraf and plain and not masked
        if n > 2 and nclip > 0:
            h = n // 2
            middle = (good[h] + good[h - 1]) / two if n % 2 == 0 else good[h]
            clip = middle + nclip * (middle - good[0])
            while n > 0 and not (good[n - 1] < clip
                                 or (not as_iraf and good[n - 1] <= good[0])):
                n -= 1
        if n == 0:
            out[p] = blank
            continue
        first = 0
        most = 2 if simple else max(2, navg)
        while n - 2 * first > most:
            first += 1
        n = n - 2 * first
        total = good[first]
        for i in range(first + 1, first + n):
            total = total + good[i]
        out[p] = total / np.float32(n)
        used[p] = min(navg, images) if simple else n
    return out, used


def value(stack, bad, exclude: int | None = None, nclip: float = 0.0, navg: int = 1,
          blank: float = 0.0, plain: bool = False, as_iraf: bool = False):
    """The filter of a stack (images, ...), and the number of values averaged. `exclude` is
    an index of the stack; `plain` says IRAF would take rmsorted's median here."""
    stack = np.asarray(stack, f32)
    flat = np.ascontiguousarray(stack.reshape(stack.shape[0], -1))
    masks = np.ascontiguousarray(np.asarray(bad, bool).reshape(stack.shape[0], -1))
    out, used = _filter(flat, masks, -1 if exclude is None else exclude, f32(nclip), int(navg),
                        f32(blank), plain, as_iraf)
    return out.reshape(stack.shape[1:]), used.reshape(stack.shape[1:])


def short(values, as_iraf: bool = False) -> np.ndarray:
    """The short storage: the nearest integers, kept as reals."""
    moved = np.asarray(values, f32) + f32(0.5)
    return (np.trunc(moved) if as_iraf else np.floor(moved)).astype(f32)


# ---------------------------------------------------- the mode of an image

NSAMPLE, NLINES, FRACTION = 100000, 10, 0.9


def sample(data, mask=None) -> np.ndarray:
    """xt_sample: up to 100 000 pixels, whole lines spread over the image, none masked."""
    data = np.asarray(data)
    lines = data.reshape(-1, data.shape[-1])
    bad = None if mask is None else np.asarray(mask).reshape(lines.shape) != 0
    nc, npix = lines.shape[1], lines.size
    if npix < NLINES:
        flat = lines.ravel()
        return flat if bad is None else flat[~bad.ravel()]
    pstep = f32(f32(npix) / f32(min(npix, NSAMPLE)))
    cstep = f32(nc // min(min(npix, NSAMPLE) // NLINES, nc))
    columns = []
    c = f32((cstep - f32(0.01)) / f32(2))
    while c < nc:
        at = int(np.floor(c + f32(0.5)))
        columns.append(min(at, nc - 1))
        c = f32(c + cstep)
    columns = np.array(columns)
    found, count = [], 0
    p = f32((pstep - f32(0.01)) / f32(2))
    while p < npix and count < NSAMPLE:
        line = int(np.floor(float(p) + 0.5)) // nc
        if line >= len(lines):
            break
        if bad is None:
            take = columns[:NSAMPLE - count]
        else:
            fine = ~bad[line, columns]
            take = columns[fine][:NSAMPLE - count]
        found.append(lines[line, take])
        count += len(take)
        steps = np.full(len(columns) + 1, pstep, f32)
        steps[0] = p
        p = np.add.accumulate(steps, dtype=f32)[-1]
    return np.concatenate(found) if found else lines.ravel()[:0]


def statistics(values, integer: bool = False):
    """xt_stat: the mean, the sigma, the median and the mode of a sample, the mode the middle
    of the fullest bin of 0.1 sigma, moved in steps of 0.01 sigma."""
    from .igsfit import aavg

    s = np.sort(np.asarray(values, f32))
    n = len(s)
    if n < 2:
        only = float(s[0]) if n else 0.0
        return only, 0.0, only, only
    frac = f32(FRACTION)
    i = max(1, int(f32(1) + f32(n) * (f32(1) - frac) / f32(2)))
    j = min(n, int(f32(1) + f32(n) * (f32(1) + frac) / f32(2)))
    mean, sigma = aavg(s[i - 1:j])
    middle = s[n // 2 - 1]
    z1 = middle - f32(2) * f32(sigma)
    if z1 < s[0]:
        i = 1
    else:
        while i > 1 and not s[i - 1] <= z1:
            i -= 1
    z1 = s[i - 1]
    if middle + f32(2) * f32(sigma) > s[n - 1]:
        j = n               # IRAF puts it in i, and then finds no mode
    z2 = s[j - 1]
    if n < 10:
        return mean, sigma, float(middle), float(middle)
    if abs(float(z1) - float(z2)) <= 1e-6 * max(abs(float(z1)), abs(float(z2))):
        return mean, sigma, float(middle), float(z1)
    step, width = f32(0.01) * f32(sigma), f32(0.1) * f32(sigma)
    if integer:
        step, width = max(f32(1), step), max(f32(1), width)
    return mean, sigma, float(middle), float(_mode(s, i - 1, j - 1, z1, step, width))


@jit
def _mode(s, i, j, z1, step, width):
    z1 = z1 - step
    k = i
    most = 0
    mode = np.float32(0)
    while True:
        z1 = z1 + step
        z2 = z1 + width
        while i < j and s[i] < z1:
            i += 1
        while k < j and s[k] < z2:
            k += 1
        if k - i > most:
            most = k - i
            mode = s[(i + k + 2) // 2 - 1]
        if k >= j:
            return mode
