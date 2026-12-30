"""Regions painted on a mask, as mskregions does it: line by line, from one column to another.

They are not mskexpr's regions (core/mskregions.py), which ask of each pixel whether its centre
is inside. Here a circle goes from int(x - dx) to int(x + dx) on each line, so that it takes in
the pixel its left side only touches; the sides of a polygon are rounded to the nearest pixel.

From iraf-community 2.18: pkg/proto/maskexpr/{mesetreg.x,peregfuncs.x,peregufcn.x,megeom.x}.
See LICENSES/IRAF-COPYRIGHT.

IRAF brings every column to the mask's edge, and on the lines where a region is wholly past the
left or the right one it still marks the pixel at the edge, and in the hole of an annulus too.
Here what is outside the mask marks nothing.
"""

from __future__ import annotations

import math

import numpy as np

from .mskregions import RADIAN, SMALL_NUMBER, _cos, _intercept, _nint, _pyclip, _sin, expand

real = np.float32
TOL = 0.0001
MAX_VERTICES = 100
#: The numbers each region is given by; polygon and pannulus take vertices.
NUMBERS = {"circle": 3, "ellipse": 5, "box": 4, "rectangle": 5, "vector": 5, "pie": 4,
           "cannulus": 4, "eannulus": 6, "rannulus": 6, "point": 2}
NAMES = ("circle", "ellipse", "box", "rectangle", "polygon", "vector", "columns", "lines",
         "pie",
         "cannulus", "eannulus", "rannulus", "pannulus", "point")


def name_of(word: str) -> str | None:
    """strdic: a region's name, or the beginning of only one."""
    if word in NAMES:
        return word
    found = [n for n in NAMES if n.startswith(word)] if word else []
    return found[0] if len(found) == 1 else None


def _mark(row, x1: int, x2: int, value: bool = True) -> None:
    row[max(x1, 1) - 1:max(min(x2, row.size), 0)] = value


def _between(low, high, ny: int) -> range:
    """The lines from int(low) to int(high), of the mask's."""
    first = max(1, min(ny, int(low)))
    return range(first, max(first, min(ny, int(high))) + 1)


def _off(low, high, size: int) -> bool:
    return bool(high < 0.5 or low > size + 0.5)


def _root(value):
    return real(math.sqrt(value)) if value > 0 else real(0)


def _circle(xc, yc, radius):
    """The columns of a circle on a line, or None."""
    def ends(y):
        dy = abs(real(yc - y))
        if not dy < radius:
            return None
        dx = _root(real(real(radius * radius) - real(dy * dy)))
        return int(real(xc - dx)), int(real(xc + dx))
    return ends, radius, radius


def _ellipse(xc, yc, a, ratio, theta):
    """me_ellgeom, and the columns of the ellipse on a line."""
    cost, sint = _cos(real(theta / RADIAN)), _sin(real(theta / RADIAN))
    costsq, sintsq = real(cost * cost), real(sint * sint)
    asq = real(a * a)
    bsq = real(real(ratio * a) ** 2)
    aa = real(real(bsq * costsq) + real(asq * sintsq))
    bb = real(real(real(real(2) * real(bsq - asq)) * cost) * sint)
    cc = real(real(asq * costsq) + real(bsq * sintsq))
    ff = real(asq * bsq)
    with np.errstate(all="ignore"):
        square = real(bb * bb)
        dx = _root(real(ff / real(aa - real(real(square / real(4)) / cc))))
        dy = _root(real(ff / real(cc - real(real(square / real(4)) / aa))))
        aa, bb, cc, ff = (real(v / asq) for v in (aa, bb, cc, ff))

    def ends(y):
        off = real(y - yc)
        if not abs(off) < dy:
            return None
        b, c = real(bb * off), real(cc * real(off * off))
        root = _root(real(real(b * b) - real(real(real(4) * aa) * real(c - ff))))
        x1 = real(real(real(-b - root) / real(2)) / aa)
        x2 = real(real(real(-b + root) / real(2)) / aa)
        return int(real(xc + min(x1, x2))), int(real(xc + max(x1, x2)))
    return ends, dx, dy


def _oval(out, xc, yc, shape, hole=None) -> None:
    ends, dx, dy = shape
    ny, nx = out.shape
    if _off(real(yc - dy), real(yc + dy), ny) or _off(real(xc - dx), real(xc + dx), nx):
        return
    for y in _between(real(yc - dy), real(yc + dy), ny):
        found = ends(y)
        if found is None:
            continue
        _mark(out[y - 1], *found)
        inner = hole[0](y) if hole else None
        if inner is not None:
            _mark(out[y - 1], inner[0] + 1, inner[1] - 1, False)


def _corners(xc, yc, a, ratio, theta):
    """me_rectgeom, about a centre."""
    cost, sint = _cos(real(theta / RADIAN)), _sin(real(theta / RADIAN))
    b = real(ratio * a)
    xs, ys = [], []
    for x, y in ((a, b), (-a, b), (-a, -b), (a, -b)):
        xs.append(real(xc + real(real(x * cost) - real(y * sint))))
        ys.append(real(yc + real(real(x * sint) + real(y * cost))))
    return xs, ys


def _crossings(xv, yv, y):
    """pe_upolygon: where a line meets the sides, as (column, how many, does it cross)."""
    nseg = len(xv) - 1
    y = real(y)
    found = []
    for i in range(1, nseg + 1):
        before = nseg if i == 1 else i - 1
        after = 1 if i == nseg else i + 2
        x1, x2, y1, y2 = xv[i - 1], xv[i], yv[i - 1], yv[i]
        if y1 > y2:
            x1, x2, y1, y2, before, after = x2, x1, y2, y1, after, before
        if not (y > y1 - TOL and y < y2 + TOL):
            continue
        y_before, y_after = yv[before - 1], yv[after - 1]
        if y2 - y1 > TOL:
            p1 = p2 = real(x1 + real(real(real(x2 - x1) / real(y2 - y1)) * real(y - y1)))
            if abs(p1 - x1) < TOL and abs(y - y1) < TOL:
                cross = y_before - y1 < 0
            elif abs(p1 - x2) < TOL and abs(y - y2) < TOL:
                cross = y_after - y2 > 0
            else:
                cross = True
        else:
            p1, p2 = x1, x2
            cross = real(y_before - y) * real(y_after - y) < 0
        i1, i2 = sorted((_nint(p1), _nint(p2)))
        found.append([i1, i2 - i1 + 1, bool(cross)])
    return found


def _joined(found):
    """Those that overlap made one."""
    for j in range(len(found)):         # a selection sort: IRAF's order among equals
        low = min(range(j, len(found)), key=lambda k: found[k][0])
        found[j], found[low] = found[low], found[j]
    out = [list(found[0])]
    for x, n, cross in found[1:]:
        last = out[-1]
        if last[0] <= x <= last[0] + last[1] - 1:
            last[1] = max(last[1], x + n - last[0])
            last[2] = max(last[2], cross)
        else:
            out.append([x, n, cross])
    return out


def _polygon(out, xs, ys) -> None:
    ny = out.shape[0]
    xv, yv = [real(x) for x in xs], [real(y) for y in ys]
    low, high = min(yv), max(yv)
    if abs(xv[0] - xv[-1]) > TOL or abs(yv[0] - yv[-1]) > TOL:
        xv.append(xv[0])
        yv.append(yv[0])
    for y in _between(low, high, ny):
        found = _crossings(xv, yv, y)
        if len(found) > 1:
            found = _joined(found)
        row, ii, last = out[y - 1], 0, len(found) - 1
        if last == 0:
            _mark(row, found[0][0], found[0][0] + found[0][1] - 1)
            continue
        # Two crossings are the ends of a run; a vertex only touched is itself.
        for j in range(len(found)):
            if j <= ii and j < last:
                continue
            if ii > last:
                break
            x, n, cross = found[ii]
            if cross:
                if not found[j][2] and j < last:
                    continue
                _mark(row, x, max(x + n, found[j][0] + found[j][1]) - 1)
                ii = j + 1
            else:
                _mark(row, x, x + n - 1)
                if j >= last and j != ii:
                    _mark(row, found[j][0], found[j][0] + found[j][1] - 1)
                else:
                    ii = j


def _hollow(out, inner, outer) -> None:
    """pe_uarect and pe_uapolygon: between two polygons."""
    ny, nx = out.shape
    (ixs, iys), (oxs, oys) = ((list(x) + [x[0]], list(y) + [y[0]]) for x, y in (inner, outer))
    n = len(ixs)
    if max(oxs) < 1 or min(oxs) > nx or max(oys) < 1 or min(oys) > ny:
        return
    for y in _between(min(oys), max(oys), ny):
        work = [real(0)] * (n + 3)
        count = _pyclip(oxs, oys, n, real(nx), real(y), work)
        ends = sorted(work[:count])
        work = [real(0)] * (n + 3)
        count = _pyclip(ixs, iys, n, real(nx), real(y), work)
        holes = sorted(work[:count])
        for x1, x2 in zip(ends[::2], ends[1::2], strict=False):
            _mark(out[y - 1], int(x1), int(x2))
        for x1, x2 in zip(holes[::2], holes[1::2], strict=False):
            _mark(out[y - 1], int(x1) + 1, int(x2) - 1, False)


def _pie(out, xc, yc, angle1, angle2) -> None:
    ny, nx = out.shape
    sweep = real(angle2 - angle1)
    if abs(sweep) < SMALL_NUMBER:
        return
    if sweep < 0:
        sweep = real(sweep + real(360))
    x, y, side1 = _intercept(nx, ny, xc, yc, angle1)
    x2, y2, side2 = _intercept(nx, ny, xc, yc, angle2)
    xs, ys = [xc, x], [yc, y]
    corners = {1: (0, ny + 1), 2: (0, 0), 3: (nx + 1, 0), 4: (nx + 1, ny + 1)}
    if side1 != side2 or sweep > 180:
        while True:
            xs.append(real(corners[side1][0]))
            ys.append(real(corners[side1][1]))
            side1 = side1 % 4 + 1
            if side1 == side2:
                break
    _polygon(out, [*xs, x2], [*ys, y2])


def region(shape: tuple[int, int], name: str, numbers) -> np.ndarray:
    """The pixels of a region: shape is (lines, columns), numbers as mskregions takes them."""
    out = np.zeros(shape, bool)
    v = [real(n) for n in numbers]
    if name == "point":
        x, y = _nint(v[0]), _nint(v[1])
        if 1 <= x <= shape[1] and 1 <= y <= shape[0]:
            out[y - 1, x - 1] = True
    elif name == "circle":
        _oval(out, v[0], v[1], _circle(*v))
    elif name == "ellipse":
        _oval(out, v[0], v[1], _ellipse(*v))
    elif name == "cannulus":
        if v[3] >= v[2]:
            _oval(out, v[0], v[1], _circle(v[0], v[1], v[3]), _circle(*v[:3]))
    elif name == "eannulus":
        if v[3] >= v[2]:
            _oval(out, v[0], v[1], _ellipse(v[0], v[1], *v[3:]),
                  _ellipse(v[0], v[1], v[2], *v[4:]))
    elif name == "box":
        x1, y1, x2, y2 = v
        if not _off(y1, y2, shape[0]) and not _off(x1, x2, shape[1]):
            for y in range(max(1, _nint(y1)), min(shape[0], _nint(y2)) + 1):
                _mark(out[y - 1], _nint(x1), _nint(x2))
    elif name == "rectangle":
        _polygon(out, *_corners(*v))
    elif name == "vector":
        x1, y1, x2, y2, width = v
        dx, dy = real(x2 - x1), real(y2 - y1)
        half = real(real(math.sqrt(real(real(dx * dx) + real(dy * dy)))) / real(2))
        if half > 0:
            theta = real(real(math.atan2(dy, dx)) * RADIAN)
            _polygon(out, *_corners(real(real(x1 + x2) / real(2)),
                                    real(real(y1 + y2) / real(2)),
                                    half, real(width / half), theta))
    elif name == "polygon":
        _polygon(out, v[0::2], v[1::2])
    elif name == "pannulus":
        _hollow(out, (v[1::2], v[2::2]), expand(v[1::2], v[2::2], v[0]))
    elif name == "rannulus":
        xc, yc, a1, a2, ratio, theta = v
        _hollow(out, _corners(xc, yc, a1, ratio, theta), _corners(xc, yc, a2, ratio, theta))
    elif name == "pie":
        _pie(out, *v)
    return out
