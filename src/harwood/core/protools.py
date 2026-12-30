"""The sums of proto's small tasks: imcntr's centre, epix's statistics, ringavg's rings,
interp's curve and the text of fields and joinlines.

From iraf-community 2.18: pkg/proto/{t_imcntr.x,epix.x,t_imscale.x,ringavg.cl,intrp.f,fields.x,
t_joinlines.x} and pkg/plot/t_pradprof.x. See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math

import numpy as np

f32 = np.float32


# -------------------------------------------------------------- imcntr

def _middle(v):
    """mpc_getcenter: the centre of gravity of what is over the mean, from 0; None if flat."""
    from .evvexpr import _awvg

    level = f32(_awvg(np.asarray(v, np.float64), 0, 0)[1])
    over = v > level
    if not over.any():
        return None
    height = (v[over] - level).astype(f32)
    at = np.flatnonzero(over).astype(f32)
    weight = np.add.accumulate(height, dtype=f32)[-1]
    return f32(np.add.accumulate((at * height).astype(f32), dtype=f32)[-1] / weight)


def center(data, x: float, y: float, box: int) -> tuple[float, float]:
    """mpc_cntr: the centre of a star near x, y, in a box moved once if it was off by a pixel.

    Where the box is cut by the edge of the image and is no longer square, IRAF takes the wrong
    pixels for y (mpc_colsum); here it is the sum of each line."""
    ny, nx = data.shape
    half = (box - 1) // 2
    x0, y0 = f32(x), f32(y)
    for turn in range(2):
        x1 = int(f32(max(x0 - half, f32(1)) + f32(0.5)))
        x2 = int(f32(min(x0 + half, f32(nx)) + f32(0.5)))
        y1 = int(f32(max(y0 - half, f32(1)) + f32(0.5)))
        y2 = int(f32(min(y0 + half, f32(ny)) + f32(0.5)))
        cut = data[y1 - 1:y2, x1 - 1:x2].astype(f32)
        if not cut.size:
            return None
        xc = _middle(np.add.accumulate(cut, axis=0, dtype=f32)[-1])
        yc = _middle(np.add.accumulate(cut, axis=1, dtype=f32)[:, -1])
        if xc is None or yc is None:
            return float(x0), float(y0)
        xc, yc = f32(xc + f32(x1)), f32(yc + f32(y1))
        if turn == 0 and (abs(xc - x0) > 1 or abs(yc - y0) > 1):
            x0, y0 = xc, yc
    return float(xc), float(yc)


# ---------------------------------------------------------------- epix

def around(data, x: int, y: int, box: int, ksigma: float):
    """The pixels about one, their columns and lines, and (median, mean, sigma, how many)."""
    from .evvexpr import REAL, Op, _arav_of

    half = max(1, box // 2)
    x1, x2 = max(1, x - half), min(data.shape[1], x + half)
    y1, y2 = max(1, y - half), min(data.shape[0], y + half)
    cut = data[y1 - 1:y2, x1 - 1:x2].astype(f32)
    values = np.sort(cut.ravel())
    mean, sigma, left = _arav_of(Op(REAL, values), f32(ksigma))
    median = values[(values.size + 1) // 2 - 1]
    return cut, (x1, y1), (float(median), mean, sigma, left)


# ------------------------------------------------------------- ringavg

def rings(data, xc: float, yc: float, r1: float, r2: float, dr: float, listed: bool = False):
    """The mean of each ring about a centre: (inner radius, outer, pixels, mean, standard
    deviation, error of the mean).

    IRAF reads the radii back from pradprof's list, where they have two decimals, and a pixel
    at 2.004 is in the ring that ends at 2. `listed` does so too."""
    from . import iraffmt

    ny, nx = data.shape
    xc, yc, limit = f32(xc), f32(yc), f32(r2)
    half = math.floor(float(limit) + 1.5)
    x1 = max(1, int(f32(max(xc - half, f32(1)) + f32(0.5))))
    x2 = int(f32(min(xc + half, f32(nx)) + f32(0.5)))
    y1 = max(1, int(f32(max(yc - half, f32(1)) + f32(0.5))))
    y2 = int(f32(min(yc + half, f32(ny)) + f32(0.5)))
    if x2 < x1 or y2 < y1:
        return []
    cut = data[y1 - 1:y2, x1 - 1:x2].astype(f32)
    dx = (xc - np.arange(x1, x2 + 1, dtype=f32)).astype(f32)
    dy = (yc - np.arange(y1, y2 + 1, dtype=f32)).astype(f32)
    square = (dx[None, :] ** 2 + dy[:, None] ** 2).astype(f32)
    inside = square <= f32(limit * limit)
    radius = np.sqrt(square[inside]).astype(np.float64)
    value = cut[inside].astype(np.float64)
    if listed:
        radius = np.array([float(f"{r:.2f}") for r in radius])
        value = np.array([float(iraffmt.g(float(v))) for v in value])
    order = np.argsort(radius, kind="stable")
    radius, value = radius[order], value[order]
    kept = (radius >= r1) & (radius <= r2)
    radius, value = radius[kept], value[kept]
    found, at = [], 0
    while at < radius.size:
        # A pixel on the line between two rings is in the inner one.
        low = int(radius[at] / dr) * dr
        end = max(int(np.searchsorted(radius, low + dr, side="right")), at + 1)
        part = value[at:end]
        n, mean = part.size, float(part.mean())
        scatter = math.sqrt(float(((part - mean) ** 2).sum()) / (n - 1)) if n > 1 else 0.0
        found.append((low, low + dr, n, mean, scatter, scatter / math.sqrt(n)))
        at = end
    return found


# -------------------------------------------------------------- interp

def _index(xtab, x: float) -> int:
    """srch: the point just above x, from 1; 2 below the table and the last above it."""
    n = len(xtab)
    way = 1.0 if xtab[-1] >= xtab[0] else -1.0
    for i in range(1, n):
        if not (x - xtab[i]) * way > 0:
            return i + 1
    return n


def _parabola(x, t, u):
    a1, a2, a3 = x - t[0], x - t[1], x - t[2]
    return (a2 / (t[0] - t[1]) * a3 / (t[0] - t[2]) * u[0]
            + a1 / (t[1] - t[0]) * a3 / (t[1] - t[2]) * u[1]
            + a1 / (t[2] - t[0]) * a2 / (t[2] - t[1]) * u[2])


def interpolate(xtab, ytab, x: float, linear: bool = False) -> float:
    """lintrp, and intrp: two parabolas, by the points on each side, blended. In double, as
    proto's are; core/flux.py has xtools', in single."""
    n = len(xtab)
    if n == 1:
        return ytab[0]
    k = _index(xtab, x)
    if linear:
        return ytab[k - 2] + (x - xtab[k - 2]) * (ytab[k - 1] - ytab[k - 2]) \
            / (xtab[k - 1] - xtab[k - 2])
    al = (x - xtab[k - 2]) / (xtab[k - 1] - xtab[k - 2])
    s = al * ytab[k - 1] + (1 - al) * ytab[k - 2]
    if n == 2:
        return s
    left = _parabola(x, xtab[k - 3:k], ytab[k - 3:k]) if k > 2 else None
    right = _parabola(x, xtab[k - 2:k + 1], ytab[k - 2:k + 1]) if k < n else None

    def slope(i):
        return abs((ytab[i] - ytab[i - 1]) / (xtab[i] - xtab[i - 1]))

    def alone(p, a, b):
        """The parabola there is, and the line, by how much two slopes differ."""
        weight = 1 - abs(a - b) / (a + b) if a + b != 0 else 1.0
        return s + weight * (p - s)

    if left is None:
        left = alone(right, slope(k), slope(k - 1))
    elif right is None:
        right = alone(left, slope(k - 2), slope(k - 1))
    e1, e2 = abs(left - s), abs(right - s)
    if not e1 + e2 > 0:
        return s
    bt = e1 * al / (e1 * al + (1 - al) * e2)
    return bt * right + (1 - bt) * left


# ------------------------------------------------------ fields, joinlines

def records(text: str):
    """getlongline: (number of the line, line), without comments and .help blocks, and with
    lines ended by a backslash joined to the next."""
    held, helping = "", False
    number = 0
    for number, line in enumerate(text.splitlines(), 1):
        if helping:
            helping = not line.startswith(".endhelp")
            continue
        if line.startswith("#"):
            continue
        if line.startswith(".help"):
            helping = True
            continue
        if line.endswith("\\"):
            held += line[:-1]
            continue
        yield number, held + line
        held = ""
    if held:
        yield number, held


def words(line: str) -> list[str]:
    """ctowrd: the words of a line, one in quotes whole."""
    from .imwcs import _ctowrd

    found, at = [], 0
    while line[at:].strip(" \t"):
        word, at = _ctowrd(line, at)
        found.append(word)
    return found
