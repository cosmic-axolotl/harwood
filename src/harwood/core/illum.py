"""The illumination of a flat or of a blank sky: t_mkskycor.x's growing boxcar.

The box is small at the edges and large in the middle, and what stands out of the lines
already smoothed is left out before it enters the average. Everything is single precision
and in IRAF's order, so the pixels are IRAF's, but for one thing: when the largest and the
smallest box in y differ by an odd number, IRAF never takes the first line out of the moving
sum, and it goes into every line of the result -- up to a fifth of the last ones. Here the
largest box is one line larger, as IRAF itself does in x.
"""

from __future__ import annotations

import numpy as np

f32 = np.float32
NITERATE = 10


def _nint(value: float) -> int:
    return int(np.floor(value + 0.5)) if value >= 0 else -int(np.floor(-value + 0.5))


def boxes(least: float, most: float, length: int) -> tuple[int, int]:
    """The smallest and largest box along an axis: below 1 a fraction of it. They differ by
    an even number, as the box grows by two."""
    least, most = (f32(f32(v) * f32(length)) if v < 1 else f32(v) for v in (least, most))
    small = max(1, min(length, _nint(float(min(least, most)))))
    large = max(1, min(length, _nint(float(max(least, most)))))
    if (large - small) % 2:
        large += 1 if large < length else -1
    return small, large


def _running(values: np.ndarray) -> np.ndarray:
    """The partial sums, one addition at a time in single precision."""
    return np.add.accumulate(values, dtype=f32)


class _Columns:
    """agboxcar for one number of columns: the sum of some lines, smoothed along x."""

    def __init__(self, ncols: int, small: int, large: int) -> None:
        grow, slide = (large - small) // 2, ncols - large
        edge = (small + 1) // 2
        shrink = max(0, ncols - edge - (edge + grow + slide))
        self.small, self.edge, self.ncols = small, edge, ncols
        # The order of the additions: what enters, and what enters and leaves.
        enter = np.arange(large)
        pairs = np.empty(2 * slide, dtype=int)
        pairs[0::2], pairs[1::2] = np.arange(large, ncols), np.arange(slide)
        leave = np.arange(slide, slide + 2 * shrink)
        self.index = np.concatenate((enter, pairs, leave))
        self.sign = np.ones(self.index.size, dtype=f32)
        self.sign[large + 1:large + 2 * slide:2] = -1
        self.sign[large + 2 * slide:] = -1
        self.at = np.concatenate((
            [small - 1], small - 1 + 2 * np.arange(1, grow + 1),
            large - 1 + 2 * np.arange(1, slide + 1),
            large + 2 * slide - 1 + 2 * np.arange(1, shrink + 1)))
        self.width = np.concatenate((
            [small], small + 2 * np.arange(1, grow + 1), np.full(slide, large),
            large - 2 * np.arange(1, shrink + 1)))
        self.tail = ncols - (edge + grow + slide + shrink)

    def spread(self, values: np.ndarray) -> np.ndarray:
        return np.concatenate((np.repeat(values[:1], self.edge), values[1:],
                               np.repeat(values[-1:], self.tail)))

    def __call__(self, line: np.ndarray, lines: int) -> np.ndarray:
        sums = _running(line[self.index] * self.sign)[self.at]
        return self.spread(sums / (self.width * lines).astype(f32))


def _clean(data, average, total, low, high) -> int:
    """boxclean: what stands out of the average becomes the average, in the line and in the
    sum. In place; how many."""
    resid = data - average
    rms = f32(np.sqrt(float(_running(resid * resid)[-1] / f32(data.size))))
    out = (resid < f32(-low * rms)) | (resid > f32(high * rms))
    data[out] = average[out]
    total[out] = total[out] - resid[out]
    return int(out.sum())


def illumination(image, xbox: tuple[int, int], ybox: tuple[int, int],
                 clip: tuple[float, float] | None = (2.5, 2.5)):
    """illumination and qillumination: the smooth image, and in how many pixels each average
    was taken (for the variance). `xbox` and `ybox` are as `boxes` gives them; `clip` the
    low and high rejection in rms, None for none."""
    lines = np.array(image, dtype=f32)
    ny, nx = lines.shape
    small, large = ybox
    smooth = _Columns(nx, *xbox)
    out = np.empty((ny, nx), dtype=f32)
    counts = np.empty(ny, dtype=int)
    total = np.zeros(nx, dtype=f32)
    limits = None if clip is None else tuple(f32(max(1.0, v)) for v in clip)

    for line in range(small):
        total = lines[line] + total
    scale = small
    average = smooth(total, scale)
    if limits:
        # With one box size IRAF starts at the last of the lines: the order of the sums.
        order = range(small) if small != large else [small - 1, *range(small - 1)]
        for _ in range(NITERATE):
            if not sum(_clean(lines[k], average, total, *limits) for k in order):
                break
            average = smooth(total, scale)
    edge = (small + 1) // 2
    out[:edge], counts[:edge] = average, scale
    done, taken = edge, small

    def enter(k):
        nonlocal total
        total = total + lines[k]

    while taken < large:
        for _ in range(2):
            enter(taken)
            scale += 1
            if limits:
                _clean(lines[taken], average, total, *limits)
                average = smooth(total, scale)
            taken += 1
        if not limits:
            average = smooth(total, scale)
        out[done], counts[done] = average, scale
        done += 1
    while taken < ny:
        total = total - lines[taken - large]
        enter(taken)
        if limits:
            _clean(lines[taken], average, total, *limits)
        average = smooth(total, scale)
        out[done], counts[done] = average, scale
        taken += 1
        done += 1
    first = ny - large
    while done < ny - edge:
        total = total - lines[first]
        total = total - lines[first + 1]
        first += 2
        scale -= 2
        out[done], counts[done] = smooth(total, scale), scale
        done += 1
    if done < ny:
        out[done:], counts[done:] = smooth(total, scale), scale
    return out, counts[:, None] * smooth.spread(smooth.width)[None, :]


def mean(smooth, ybox: tuple[int, int]) -> np.float32:
    """The CCDMEAN of an illumination, summed as illumination does: the lines at the edges,
    all the same, once and multiplied."""
    edge = (ybox[0] + 1) // 2
    last = max(edge, len(smooth) - edge)
    total = f32(f32(edge) * _running(smooth[0])[-1])
    for line in smooth[edge:last]:
        total = f32(total + _running(line)[-1])
    if last < len(smooth):
        total = f32(total + f32(f32(len(smooth) - last) * _running(smooth[-1])[-1]))
    return f32(total / f32(smooth.size))


def reciprocal(values, instead: float) -> tuple[np.ndarray, int]:
    """arczr: one over each, `instead` where it is zero; and how many those were."""
    return quotient(np.ones_like(values), values, instead)


def quotient(a, b, instead: float) -> tuple[np.ndarray, int]:
    """advzr: a / b, `instead` where b is zero; and how many those were."""
    a, b = np.asarray(a, dtype=f32), np.asarray(b, dtype=f32)
    zero = b == 0
    return np.where(zero, f32(instead), a / np.where(zero, f32(1), b)), int(zero.sum())
