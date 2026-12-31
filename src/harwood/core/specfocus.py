"""IRAF's specfocus: how wide the lines of arc spectra are at each focus, from the
autocorrelation, and the focus that makes them narrowest.

From iraf-community 2.18, noao/obsutil/src/specfocus/t_specfocus.x, in single precision and
in its order. See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import icfit
from .asi import Interpolant, _poly

f32 = np.float32


@dataclass
class Sample:
    """One stretch of spectrum in one image: its spectrum, its correlation and its width."""

    x: float
    y: float
    focus: float | None
    spectrum: np.ndarray | None = None
    profile: Interpolant | None = None
    width: float | None = None
    shift: float | None = None
    deleted: bool = False


@dataclass
class Frame:
    """An image, or the best of all: samples[j][i], line j and column i of the grid."""

    image: str
    focus: float | None
    level: float
    axis: int
    x: tuple[int, int, int]      # where the columns' samples begin, their size, how many
    y: tuple[int, int, int]
    samples: list[list[Sample]] = field(default_factory=list)
    width: float | None = None
    spectra: np.ndarray | None = None

    def __post_init__(self):
        (x1, dx, nx), (y1, dy, ny) = self.x, self.y
        self.samples = [[Sample(x1 + (i + 0.5) * dx, y1 + (j + 0.5) * dy, self.focus)
                         for i in range(nx)] for j in range(ny)]

    def flat(self) -> list[Sample]:
        return [s for row in self.samples for s in row]


def grid(shape, multispec: bool, axis: int, slit1: int | None, slit2: int | None,
         nspectra: int, ndisp: int):
    """The samples of an image of (lines, columns): (first, size, how many) in x and in y,
    and the axis of the dispersion."""
    size = (shape[1], shape[0])
    if multispec:
        axis = 1
    across = size[2 - axis]
    i, j = 1 if slit1 is None else slit1, across if slit2 is None else slit2
    a1 = max(1, min(i, j))
    da = min(across, max(i, j)) - a1 + 1
    if da < 1:
        raise ValueError("Error in slit limits")
    na = da if multispec else min(nspectra, da)
    da //= na
    npix = size[axis - 1]
    # IRAF divides by zero with fewer than 100 pixels along the dispersion.
    nb = max(1, min(ndisp, npix // 100))
    db = npix // nb
    b1 = 1 + (npix - nb * db) // 2
    along, across_ = (b1, db, nb), (a1, da, na)
    return (along, across_, axis) if axis == 1 else (across_, along, axis)


def load(frame: Frame, data: np.ndarray) -> None:
    """Add up the lines or the columns of each spectrum, and cut the samples out of it."""
    from .ccdsections import asum

    data = np.asarray(data, f32)
    along, (a1, da, na) = (frame.x, frame.y) if frame.axis == 1 else (frame.y, frame.x)
    b1, db, nb = along
    spectra = []
    for k in range(na):
        first = a1 - 1 + k * da
        if frame.axis == 1:
            total = np.zeros(data.shape[1], f32)
            for line in data[first:first + da]:
                total = total + line
        else:
            total = np.array([asum(line[first:first + da]) for line in data], f32)
        spectra.append(total)
        for n in range(nb):
            sample = frame.samples[k][n] if frame.axis == 1 else frame.samples[n][k]
            sample.spectrum = total[b1 - 1 + n * db:b1 - 1 + (n + 1) * db]
    frame.spectra = np.array(spectra)


def prepare(spectrum: np.ndarray, lag: int) -> np.ndarray:
    """spf_prep: take the continuum out, taper both ends and leave room for the lags."""
    n = spectrum.size
    x = np.arange(1, n + 1, dtype=float)
    fit = icfit.fit(x, spectrum, function="chebyshev", order=3, low_reject=3.0,
                    high_reject=1.0, niterate=5, grow=1.0, xrange=(1.0, float(n)))
    rest = (np.asarray(spectrum, f32) - np.asarray(fit(x), f32)).astype(f32)
    i = np.arange(1, n + 1)
    pi = f32(math.pi)
    taper = np.ones(n, f32)
    low, high = i < lag, i > n - lag + 1
    taper[high] = (f32(1) - np.cos(pi * (n + 1 - i[high]).astype(f32) / f32(lag))) / f32(2)
    taper[low] = (f32(1) - np.cos(pi * i[low].astype(f32) / f32(lag))) / f32(2)
    return np.concatenate([np.zeros(lag, f32), taper * rest, np.zeros(lag, f32)])


def correlate(one: np.ndarray, two: np.ndarray, lag: int, level: float):
    """spf_corr: (the profile, where its peak is, how wide it is), by steps of 0.01."""
    n = one.size
    here = one[lag:n - lag]
    profile = np.array([np.add.accumulate(here * two[lag - j:n - lag - j])[-1]
                        for j in range(-lag, lag + 1)], f32)
    size = profile.size
    curve = Interpolant("spline3", profile)
    steps = np.add.accumulate(np.concatenate(
        [[f32(1)], np.full(100 * size + 10, f32(0.01))]).astype(f32))
    steps = steps[steps <= size]
    values = _at(curve, steps)
    low, high = values.min(), values.max()
    at = int(np.argmax(values)) if high > values[0] else 0
    center = steps[at]
    curve = Interpolant("spline3", ((profile - low) / f32(high - low)).astype(f32))

    def walk(step):
        room = int(100 * size + 10)
        path = np.add.accumulate(np.concatenate(
            [[center], np.full(room, f32(step))]).astype(f32))
        inside = (path >= 1) & (path <= size)
        last = room if inside.all() else int(np.argmin(inside))
        above = _at(curve, path[:last]) > f32(level)
        return path[last if above.all() else int(np.argmin(above))]

    left, right = walk(-0.01), walk(0.01)
    width = f32(f32(f32(right - left) - f32(0.01)) / f32(math.sqrt(2.0)))
    return curve, float(f32(f32(center - f32(lag)) - f32(1))), float(width)


def _at(curve: Interpolant, x: np.ndarray) -> np.ndarray:
    """asieval of a spline at many points."""
    near = x.astype(int)
    dx = (x - near.astype(f32)).astype(f32)
    c0, c1, c2, c3 = _poly(curve.coeff, near + 1)
    return (c0 + dx * (c1 + dx * (c2 + dx * c3))).astype(f32)


def measure(frames: list[Frame], lag: int, shifts: bool) -> None:
    """The width of every sample, and its shift from the middle spectrum's."""
    for frame in frames:
        rows = frame.samples if frame.axis == 1 else list(zip(*frame.samples, strict=True))
        middle = (len(rows) + 1) // 2 - 1
        ready = [[prepare(s.spectrum, lag) for s in row] for row in rows]
        for k, row in enumerate(rows):
            for n, sample in enumerate(row):
                sample.profile, sample.shift, sample.width = correlate(
                    ready[k][n], ready[k][n], lag, frame.level)
                if shifts and k != middle:
                    # IRAF keeps the profile of this one, too: the plots show it.
                    sample.profile, sample.shift, _ = correlate(
                        ready[k][n], ready[middle][n], lag, frame.level)


def parabola(x, y, z):
    """spf_parab: where the parabola through three points is lowest, its value there and z's
    between the points."""
    x, y, z = (np.asarray(v, f32) for v in (x, y, z))
    x13, x23 = x[0] - x[2], x[1] - x[2]
    x213, x223 = x[0] * x[0] - x[2] * x[2], x[1] * x[1] - x[2] * x[2]
    y13, y23 = y[0] - y[2], y[1] - y[2]
    c = (y13 - y23 * x13 / x23) / (x213 - x223 * x13 / x23)
    b = (y23 - c * x223) / x23
    a = y[2] - b * x[2] - c * x[2] * x[2]
    low = -b / (f32(2) * c)
    k = 0 if low < x[1] else 2
    return (float(low), float(a + b * low + c * low * low),
            float(z[1] + (z[k] - z[1]) / (x[k] - x[1]) * (low - x[1])))


def best_focus(frames: list[Frame], average: Frame) -> Frame | None:
    """spf_fitfocus: the best focus of each sample and, averaged, of them all. Returns the
    image nearest to it."""
    for n, target in enumerate(average.flat()):
        points = [(s.focus, s.width, s.shift) for s in (f.flat()[n] for f in frames)
                  if not s.deleted]
        target.deleted = not points
        if not points:
            target.focus = target.width = target.shift = None
            continue
        kept: list[tuple] = []
        for point in sorted(points, key=lambda p: p[0]):
            if kept and _same(kept[-1][0], point[0]):
                if point[1] < kept[-1][1]:
                    kept[-1] = (kept[-1][0], *point[1:])
            else:
                kept.append(point)
        low = min(range(len(kept)), key=lambda k: kept[k][1])
        if low in (0, len(kept) - 1):
            target.focus, target.width, target.shift = kept[low]
        else:
            target.focus, target.width, target.shift = parabola(
                *zip(*kept[low - 1:low + 2], strict=True))
    good = [s for s in average.flat() if not s.deleted]
    average.focus = _mean([s.focus for s in good])
    average.width = _mean([s.width for s in good])
    for frame in frames:
        frame.width = _mean([s.width for s in frame.flat() if not s.deleted])
    if average.focus is None:
        return None
    return min(frames, key=lambda f: abs(average.focus - f.focus))


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-6 * max(abs(a), abs(b))


def _mean(values) -> float | None:
    if not values:
        return None
    total = f32(0)
    for value in values:
        total = f32(total + f32(value))
    return float(f32(total / f32(len(values))))


def report(average: Frame, best: Frame, frames: list[Frame], shifts: bool) -> list[str]:
    """spf_log, but for its first line."""
    from .iraffmt import printf

    def g(value, places=None, width=None):
        text = "INDEF" if value is None else printf(value, "g", places, width)
        return text.rjust(width or 0)

    def f(value):
        return "INDEF" if value is None else f"{value:5.2f}"

    level = int(f32(100) * f32(average.level))
    out = [f"  Best average focus at {g(average.focus)} with average width of "
           f"{f(average.width).strip()} at {level}% of peak", "",
           "  -- Average Over All Samples", "", f"\t{'':25s}Image  Focus  Width"]
    out += [f"\t{frame.image:>30s}  {g(frame.focus, 3, 5)}  {f(frame.width)}"
            for frame in frames]
    out += ["", f"  -- Image {best.image} at Focus {g(best.focus)} --"]
    if len(best.flat()) > 1:
        (x1, dx, nx), (y1, dy) = best.x, best.y[:2]
        tables = [(f"\tWidth at {level}% of Peak:", "width")]
        if shifts:
            tables.append(("\tPosition Shifts Relative To Central Sample:", "shift"))
        for title, what in tables:
            out += [""] if what == "shift" else ["", ""]
            out += [title, "", f"\t{'':9s}    Columns",
                    f"\t{'':9s}  " + "".join(f"  {x1 + i * dx:4d}-{x1 + (i + 1) * dx - 1:<4d}"
                                             for i in range(nx)),
                    "\t   Lines  +" + "-----------" * nx]
            for j, row in enumerate(best.samples):
                first, last = y1 + j * dy, y1 + (j + 1) * dy - 1
                name = f"{first:4d}-{last:<4d}"
                if dy == 1 and what == "width":
                    name = f"{first:9d}"
                out.append(f"\t{name} |" + "".join(f"   {f(getattr(s, what))}   "
                                                   for s in row))
    return [*out, ""] if len(best.flat()) > 1 else [*out, "", ""]


def focus_values(text: str, count: int) -> list[float] | None:
    """rng_open and rng_index: the first `count` values of a list as 400x-50, 1-7x2 or
    1,2,5 ('*' and nothing are 1, 2, 3...); None when it is not a list, but a keyword."""
    import re
    from pathlib import Path

    text = text.strip()
    number = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
    values: list[float] = []
    if text.startswith("@"):
        file = Path(text[1:])
        if not file.is_file():
            return None
        words = file.read_text(encoding="utf-8").replace(",", " ").split()
    else:
        words = text.replace(",", " ").split()
    for word in words or ["*"]:
        word = "1x1" if word == "*" else word
        found = re.fullmatch(rf"({number})(?:[-:]({number}))?(?:[x:]({number}))?", word)
        if found is None:
            return None
        first = float(found[1])
        step = float(found[3]) if found[3] else 1.0
        if found[2]:
            size = int(f32((float(found[2]) - first) / step + 1)) if step else 0
        else:
            size = count if found[3] else 1
        values += [float(f32(f32(first) + f32(k) * f32(step)))
                   for k in range(max(0, min(size, count)))]
    return values
