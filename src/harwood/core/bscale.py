"""IRAF's proto.bscale, pkg/proto/t_bscale.x: (image - bzero) / bscale, with the mean, the
median or the mode of a sample of the image as either.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.

Two things are not IRAF's. A section that runs backwards samples the same pixels as forwards;
IRAF samples one line of it and measures memory it never wrote. An axis shorter than the step
is sampled whole; IRAF reads it whole too, but counts one pixel of it, writes past the end of
its sample and measures the first few.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from . import advice
from .jit import jit

f32 = np.float32
BINWIDTH, BINSEP = f32(0.1), f32(0.01)
_AXIS = re.compile(r"(?:(\d+)(?::(\d+))?|(-)\*?|(\*))?(?::(-?\d+))?")


@dataclass
class Stats:
    mean: float
    median: float
    mode: float


def section(text: str, sizes: list[int], step: int) -> list[tuple[int, int, int]]:
    """bs_section: (first, last, step) along x, y...; an axis that is not named has the
    default step, and one that is has a step of 1 unless it says another."""
    out = [(1, n, step) for n in sizes]
    inside = "".join(text.split())
    if not inside:
        return out
    if inside[0] != "[" or inside[-1] != "]":
        _bad(text)
    words = inside[1:-1].split(",") if inside != "[]" else []
    if len(words) > len(sizes):
        _bad(text)
    for k, word in enumerate(words):
        if not word:
            continue
        match = _AXIS.fullmatch(word)
        if not match:
            _bad(text)
        first, last, _, _, by = match.groups()
        a, b = 1, sizes[k]
        if first:
            a = int(first)
            b = int(last) if last else a
        pace = abs(int(by)) if by else 1
        a, b = min(a, b), max(a, b)
        if a < 1 or b > sizes[k] or not pace:
            _bad(text)
        out[k] = (a, b, pace)
    return out


def _bad(text: str):
    advice.fail(f"Error in image section specification: {text}",
                "write it as '[x1:x2,y1:y2]' or, with a step, '[x1:x2:step,*]', inside the "
                "image")


def sample(data, text: str, step: int) -> np.ndarray:
    """bs_imstats' pixels, in its order."""
    cut = []
    for a, b, pace in section(text, list(reversed(data.shape)), step):
        count = (b - a) // pace + 1
        cut.append(slice(a - 1, b, (b - a) // (count - 1) if count > 1 else 1))
    return np.asarray(data[tuple(reversed(cut))], f32).ravel()


@jit
def _measure(data, binwidth, binsep):
    """bs_awvgr and the mode of bs_stats, on sorted pixels."""
    n = data.size
    total, squares = np.float32(0.0), np.float32(0.0)
    for value in data:
        total = np.float32(total + value)
        squares = np.float32(squares + np.float32(value * value))
    median = data[max(n // 2 - 1, 0)]
    mode = median
    if n == 1:
        return total, median, mode
    mean = np.float32(total / np.float32(n))
    spread = np.float32(np.float32(squares - np.float32(mean * total)) / np.float32(n - 1))
    if spread <= 0:
        return mean, median, mode
    sigma = np.float32(np.sqrt(spread))
    width, sep = np.float32(binwidth * sigma), np.float32(binsep * sigma)
    most, x1, x2, x3, y1 = 0, 1, 1, n, data[0]
    while x2 < x3:
        while data[x1 - 1] < y1:
            x1 += 1
        y2 = np.float32(y1 + width)
        while x2 < x3 and data[x2 - 1] < y2:
            x2 += 1
        if x2 - x1 > most:
            most = x2 - x1
            mode = data[(x2 + x1) // 2 - 1]
        before = y1
        y1 = np.float32(y1 + sep)
        if y1 == before:            # steps too fine for real: IRAF would not end
            break
    return mean, median, mode


def statistics(data, text: str = "", step: int = 10, lower: float | None = None,
               upper: float | None = None) -> Stats:
    pixels = sample(data, text, max(1, step))
    pixels = pixels[np.isfinite(pixels)]
    if lower is not None:
        pixels = pixels[pixels >= f32(lower)]
    if upper is not None:
        pixels = pixels[pixels <= f32(upper)]
    if not pixels.size:
        advice.fail("no pixel of the sample is within the limits",
                    "widen --lower and --upper, or sample more pixels with --step 1")
    mean, median, mode = _measure(np.sort(pixels), BINWIDTH, BINSEP)
    return Stats(float(mean), float(median), float(mode))


def scale(data, bzero: float, bscale: float) -> np.ndarray:
    """bs_scale: in double for a double image, in real for any other. The inverse of bscale
    is taken in real for both."""
    kind = np.float64 if np.asarray(data).dtype == np.float64 else f32
    by = f32(1.0) / f32(bscale)
    return (np.asarray(data, kind) + kind(-f32(bzero))) * kind(by)
