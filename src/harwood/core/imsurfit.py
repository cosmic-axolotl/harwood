"""images.imfit's imsurfit without the task: pkg/images/imfit/src/{t_imsurfit,imsurfit}.x.

A surface (core/surfit.py) fitted to the good regions of an image, to its pixels or to the
medians of boxes of them, with rejection, and what is written: the fit, the image less
it, the image over it, or the image with the rejected pixels replaced by it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import advice
from .surfit import NO_DEG_FREEDOM, SINGULAR, Surface

f32 = np.float32
OUTPUTS = ("fit", "clean", "residual", "response")
REGIONS = ("all", "columns", "rows", "border", "sections", "circle", "invcircle")


@dataclass
class Spec:
    """imsurfit's structure."""

    function: str = "legendre"
    xorder: int = 2
    yorder: int = 2
    cross_terms: bool = True
    type_output: str = "fit"
    xmedian: int = 1
    ymedian: int = 1
    median_percent: float = 50.0
    lower: float = 0.0
    upper: float = 0.0
    ngrow: int = 0
    niter: int = 0
    div_min: float | None = None

    @property
    def median(self) -> bool:
        return self.xmedian > 1 or self.ymedian > 1

    @property
    def reject(self) -> bool:
        return not self.median and self.niter > 0 and (self.lower > 0 or self.upper > 0)


# ---------------------------------------------------------------- the regions


def ranges(text: str, maximum: int) -> np.ndarray:
    """is_decode_ranges from 1 to `maximum`, as a mask: 'a-b', 'a-bxs', 'x2', '*'."""
    def wrong():
        advice.fail(f"Error decoding the ranges: {text}",
                    "write ranges, as in '1-50,80-120' or '10-200x2'")

    mask = np.zeros(maximum, bool)
    p, n, given = 0, len(text), False

    def skip(p):
        while p < n and text[p] in " \t,":
            p += 1
        return p

    def number(p):
        start = p
        while p < n and text[p].isdigit():
            p += 1
        return int(text[start:p]), p

    while True:
        a, b, step = 1, maximum, 1
        p = skip(p)
        if p >= n:
            if not given:
                mask[:] = True
            return mask
        if text[p].isdigit():
            a, p = number(p)
        elif text[p] not in "-*x":
            wrong()
        p = skip(p)
        if p < n and text[p] in "-*":
            p = skip(p + 1)
            if p < n and text[p].isdigit():
                b, p = number(p)
            elif p < n and text[p] != "x":
                wrong()
        elif not (p < n and text[p] == "x"):
            b = a
        p = skip(p)
        if p < n and text[p] == "x":
            p = skip(p + 1)
            if p < n and text[p].isdigit():
                step, p = number(p)
            elif p < n and text[p] not in "-*":
                wrong()
        if step < 1:
            wrong()
        given = True
        first, last = min(a, b), max(a, b)
        chosen = np.arange(first, last + 1, step) if last <= 10 * maximum else \
            np.arange(first, min(last, maximum) + 1, step)
        chosen = chosen[(chosen >= 1) & (chosen <= maximum)]
        mask[chosen - 1] = True


def _integers(text: str, count: int) -> list[int]:
    """The first integers of a parameter; none when there are fewer."""
    words = text.replace(",", " ").split()
    try:
        values = [int(w) for w in words[:count]]
    except ValueError:
        return []
    return values if len(values) == count else []


def good_regions(region: str, text: str, shape: tuple[int, int]) -> np.ndarray | None:
    """make_good_list, as a mask; None when it is the whole image."""
    nlines, ncols = shape
    y, x = np.arange(1, nlines + 1)[:, None], np.arange(1, ncols + 1)[None, :]
    mask = np.zeros(shape, bool)
    if region == "all":
        return None
    if region == "rows":
        mask[ranges(text, nlines), :] = True
    elif region == "columns":
        mask[:, ranges(text, ncols)] = True
    elif region == "border":
        border = (_integers(text, 1) or [0])[0]
        if border < 1:
            advice.fail(f"No border: '{text}'", "give a width of 1 or more, in pixels")
        mask = (x <= border) | (x > ncols - border) | (y <= border) | (y > nlines - border)
    elif region in ("circle", "invcircle"):
        numbers = _integers(text, 3)
        if not numbers:
            advice.fail(f"Error decoding the circle: '{text}'",
                        "give its centre and radius in pixels, as in '512 480 60'")
        xc, yc, radius = numbers
        r2 = radius**2 - (yc - y[:, 0]) ** 2
        half = np.array([int(math.sqrt(f32(v))) if v >= 0 else -1 for v in r2])[:, None]
        mask = np.abs(x - xc) <= half
        if region == "invcircle":
            mask = ~mask
    else:
        path = Path(text.strip())
        if not text.strip() or not path.is_file():
            advice.fail(f"Cannot open file ({text.strip()})",
                        "give a file with a section a line: x1 x2 y1 y2",
                        FileNotFoundError)
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                x1, x2, y1, y2 = (int(w) for w in line.split()[:4])
            except ValueError:
                continue
            x1, x2 = sorted(max(1, min(ncols, v)) for v in (x1, x2))
            y1, y2 = sorted(max(1, min(nlines, v)) for v in (y1, y2))
            mask[y1 - 1:y2, x1 - 1:x2] = True
    if not mask.any():
        advice.fail("No good regions.", "check --regions and its limits against the size "
                                        f"of the image, {ncols} x {nlines}")
    return None if mask.all() else mask


# -------------------------------------------------------------------- the fit


def _fit(data, spec: Spec, good, says: list[str]) -> Surface:
    """all_pixels and good_pixels."""
    nlines, ncols = data.shape
    sf = Surface(spec.function, spec.xorder, spec.yorder, spec.cross_terms, ncols, nlines)
    weights, lines = np.ones(ncols, f32), []
    everything = np.arange(ncols)
    for line in range(nlines):
        cols = everything if good is None else np.flatnonzero(good[line])
        if not cols.size:
            continue
        _judge(sf.fit_line(cols, line, data[line, cols], weights[:cols.size]), line, lines,
               says)
    _solve(sf, lines, says)
    return sf


def _judge(status: int, line: int, lines: list[int], says: list[str]) -> None:
    if status == NO_DEG_FREEDOM:
        says.append(f"Warning: Too few columns to fit line: {line + 1}")
        return
    if status == SINGULAR:
        says.append(f"Warning: Solution singular for line: {line + 1}")
    lines.append(line)


def _solve(sf: Surface, lines, says: list[str]) -> None:
    status = sf.solve(lines)
    if status == NO_DEG_FREEDOM:
        advice.fail("Cannot fit surface.",
                    "too few good lines or columns for these orders: lower --xorder and "
                    "--yorder, or widen the regions")
    if status == SINGULAR:
        says.append("Warning: Solution singular for surface.")


def _fit_medians(data, spec: Spec, good, says: list[str]) -> Surface:
    """all_medians and good_medians: a pixel of the fit is a box of the image."""
    nlines, ncols = data.shape
    xm, ym = spec.xmedian, spec.ymedian
    nx, ny = -(-ncols // xm), -(-nlines // ym)
    sf = Surface(spec.function, spec.xorder, spec.yorder, spec.cross_terms, nx, ny)
    fraction = f32(f32(spec.median_percent) / f32(100))
    weights, lines = np.ones(nx, f32), []
    for line in range(ny):
        rows = slice(line * ym, min((line + 1) * ym, nlines))
        if good is not None and good[rows].any(axis=1).sum() < f32(ym) * fraction:
            continue
        cols, z = [], []
        for col in range(nx):
            box = (rows, slice(col * xm, min((col + 1) * xm, ncols)))
            values = data[box].ravel() if good is None else data[box][good[box]]
            if good is not None and not values.size > fraction * f32(xm * ym):
                continue
            cols.append(col)
            z.append(np.sort(values)[(values.size + 1) // 2 - 1])
        _judge(sf.fit_line(cols, line, z, weights[:len(cols)]), line, lines, says)
    _solve(sf, lines, says)
    return sf


# -------------------------------------------------------------- the rejection


def _total(values: np.ndarray):
    """A sum in real, term by term."""
    return np.add.accumulate(values.astype(f32), dtype=f32)[-1] if values.size else f32(0)


def _near(rejected: np.ndarray, line: int, ngrow: int) -> np.ndarray:
    """grow_regions: the pixels of a line within ngrow of a rejected one. As IRAF walks
    them, a rejected pixel already covered by the one before it grows nothing itself."""
    nlines, ncols = rejected.shape
    out = np.zeros(ncols, bool)
    for j in range(max(0, line - ngrow), min(nlines - 1, line + ngrow) + 1):
        dist = int(math.sqrt(f32(ngrow**2 - (j - line) ** 2)))
        covered = -1
        for col in np.flatnonzero(rejected[j]):
            if col <= covered:
                continue
            covered = min(ncols - 1, col + dist)
            out[max(0, col - dist):covered + 1] = True
    return out


def _reject(data, spec: Spec, good, sf: Surface, says: list[str]) -> np.ndarray:
    """do_reject: get_sigma, detect_rejects and refit_surface, niter times."""
    nlines, ncols = data.shape
    x = np.arange(1, ncols + 1, dtype=f32)
    rejected = np.zeros(data.shape, bool)
    done = 0
    while True:
        residuals = np.zeros(data.shape, f32)
        total, count = f32(0), 0
        for i in range(nlines):
            cols = slice(None) if good is None else np.flatnonzero(good[i])
            if good is not None and not cols.size:
                continue
            left = data[i, cols] - sf.vector(x[cols], f32(i + 1))
            residuals[i, cols] = left
            w = (~rejected[i, cols]).astype(f32)
            total = total + _total(w * (left * left))
            count = int(f32(count) + _total(w))
        sigma = np.sqrt(total / f32(count - 1))
        low = -sigma * f32(spec.lower) if spec.lower > 0 else f32(-np.inf)
        high = sigma * f32(spec.upper) if spec.upper > 0 else f32(np.inf)
        new = ((residuals < low) | (residuals > high)) & ~rejected
        if good is not None:
            new &= good
        rejected |= new
        if not new.any():
            break
        _refit(data, spec, good, sf, rejected, says)
        done += 1
        if done >= spec.niter:
            break
    return rejected


def _refit(data, spec: Spec, good, sf: Surface, rejected, says: list[str]) -> None:
    """refit_surface: the lines with rejected pixels again, and the surface."""
    nlines, ncols = data.shape
    lines = []
    for i in range(nlines):
        cols = np.arange(ncols) if good is None else np.flatnonzero(good[i])
        if not cols.size:
            continue
        near = _near(rejected, i, spec.ngrow)
        free = cols.size - int(near.sum())
        if not near.any():
            if free >= sf.nxcoeff:
                lines.append(i)
            continue
        status = NO_DEG_FREEDOM
        if free >= sf.nxcoeff:
            status = sf.fit_line(cols, i, data[i, cols], (~near[cols]).astype(f32))
        _judge(status, i, lines, says)
    _solve(sf, lines, says)


# ----------------------------------------------------------------- the output


def _to_boxes(n: int, size: int, at: np.ndarray) -> np.ndarray:
    """amapr: pixel coordinates to those of the median boxes."""
    b1 = (f32(1) + f32(size)) / (f32(2) * f32(size))
    b2 = (f32(2) * f32(n) + f32(size) - f32(1)) / (f32(2) * f32(size))
    if n == 1:
        return np.full(at.size, b1, f32)
    scale = (b2 - b1) / (f32(n) - f32(1))
    return np.maximum(b1, np.minimum(b2, (at - f32(1)) * scale + b1)).astype(f32)


def imsurfit(data: np.ndarray, spec: Spec, good=None):
    """The output pixels in real, how many were rejected, and what IRAF warns of."""
    data = np.asarray(data, f32)
    nlines, ncols = data.shape
    says: list[str] = []
    sf = (_fit_medians if spec.median else _fit)(data, spec, good, says)
    rejected = np.zeros(data.shape, bool)
    if spec.reject:
        rejected = _reject(data, spec, good, sf, says)
    x = np.arange(1, ncols + 1, dtype=f32)
    y = np.arange(1, nlines + 1, dtype=f32)
    if spec.median:
        x, y = _to_boxes(ncols, spec.xmedian, x), _to_boxes(nlines, spec.ymedian, y)
    out = np.empty(data.shape, f32)
    for i in range(nlines):
        if spec.type_output == "clean":
            out[i] = data[i]
            near = np.flatnonzero(_near(rejected, i, spec.ngrow))
            if near.size:
                out[i, near] = sf.at(x[near], y[i])
            continue
        fit = sf.vector(x, y[i])
        if spec.type_output == "fit":
            out[i] = fit
        elif spec.type_output == "residual":
            out[i] = data[i] - fit
        else:
            none = (np.abs(fit) < f32(1e-20) if spec.div_min is None
                    else fit < f32(spec.div_min))
            out[i] = np.where(none, f32(1), data[i] / np.where(none, f32(1), fit))
    return out, int(rejected.sum()), says
