"""velvect -- a field of vectors drawn as arrows, one for each pixel of two images, u along x
and v along y.

From pkg/plot/t_velvect.x and NCAR's VELVCT and DRWVEC (sys/gio/ncarutil/velvct.f, with
gridal.f's PERIM), through core/ncar.py's SPPS and GIO: every line IRAF puts into its
metacode. The longest arrow is as long as the distance between two pixels, the others in
proportion, and an arrow under the corner of the frame says how much that is.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc., and its NCAR utilities, Copyright (c) 1986 UCAR; see
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .ncar import Spps, _ifix, _tdiv

f32 = np.float32
#: The metacode's units to a plotter's, 2 ** (15 - 10).
IS = 32
XLT, SIDE, EXT = f32(0.05), f32(0.9), f32(0.25)
RMN, RMX, SIZE = f32(160), f32(6400), 256
CL, ST, CT = f32(0.25), f32(0.382683432365090), f32(0.923879532511287)


@dataclass
class Drawing:
    """The lines, in GKI units, the texts (x, y, words, angle, size), and the length and the
    value of the longest arrow (0 for a field of zeros); where the frame is, and which of the
    lines are the field's arrows."""

    lines: list
    texts: list
    length: int
    largest: float
    viewport: tuple = ()
    arrows: slice = slice(0, 0)

    def on_pixels(self, nx: int, ny: int) -> list[np.ndarray]:
        """The arrows alone, in the images' pixels, to draw over a graph of one."""
        x1, x2, y1, y2 = (float(v) for v in self.viewport)
        out = []
        for line in self.lines[self.arrows]:
            points = np.asarray(line, float) / 32767
            out.append(np.column_stack([
                1 + (points[:, 0] - x1) / (x2 - x1) * (nx - 1),
                1 + (points[:, 1] - y1) / (y2 - y1) * (ny - 1)]))
        return out


def _dist(x, y) -> f32:
    return f32(math.sqrt(float(f32(f32(x * x) + f32(y * y)))))


def _write(spps: Spps, ix: int, iy: int, words: str, angle: int = 0) -> None:
    """WTSTR on the page, where x and y are plotter's units."""
    x, y = f32((ix - 1) / 1023.0), f32((iy - 1) / 1023.0)
    spps.plotif(0, 0, 2)
    spps.gio.set_window(spps.vp)
    spps.gio.text(x, y, words, angle, 8)
    spps.gio.set_window(spps.wd)
    spps.plotif(x, y, 0)


def _arrow(spps: Spps, n1: int, n2: int, n3: int, n4: int, longest, label: str = "") -> None:
    """DRWVEC."""
    dx, dy = f32(n3 - n1), f32(n4 - n2)
    r = _dist(dx, dy)
    if r <= 0:
        return
    if r > longest:
        for pen in (0, 1, 0):
            spps.plotit(n1, n2, pen)
        return
    c1 = CL
    if r < RMN:
        c1 = f32(f32(RMN * CL) / r)
    if r > RMX:
        c1 = f32(f32(RMX * CL) / r)

    def barb(tip, a, b):
        return _ifix(f32(f32(tip) - f32(c1 * f32(a + b))))

    n5 = barb(n3, f32(CT * dx), -f32(ST * dy))
    n6 = barb(n4, f32(CT * dy), f32(ST * dx))
    n7 = barb(n3, f32(CT * dx), f32(ST * dy))
    n8 = barb(n4, f32(CT * dy), -f32(ST * dx))
    for x, y, pen in ((n1, n2, 0), (n3, n4, 1), (n5, n6, 0), (n3, n4, 1), (n7, n8, 1),
                      (0, 0, 0)):
        spps.plotit(x, y, pen)
    if label:
        # only the one of the key, which is level: the words go over its middle
        middle = f32(f32(0.5) * f32(n1 + n3))
        up = f32(f32(0.5) * f32(n2 + n4)) + f32(1.25 * SIZE)
        _write(spps, 1 + _tdiv(_ifix(middle), IS), 1 + _tdiv(_ifix(up), IS), label)


def _encode(value) -> str:
    """fencd's (e10.3)."""
    from .iraffmt import printf

    text = printf(-abs(float(value)), "e", 3, 10).rjust(10)
    return text.replace("-", " ", 1) if value > 0 else text


def velvect(u: np.ndarray, v: np.ndarray) -> Drawing:
    """EZVEC."""
    u, v = np.asarray(u, f32), np.asarray(v, f32)
    ny, nx = u.shape
    x2 = y2 = f32(XLT + SIDE)
    wide, high = f32(nx), f32(ny)
    if f32(min(wide, high) / max(wide, high)) >= EXT:
        if nx < ny:
            x2 = f32(XLT + f32(f32(SIDE * wide) / high))
        elif nx > ny:
            y2 = f32(XLT + f32(f32(SIDE * high) / wide))
    spps = Spps((XLT, x2, XLT, y2), (1, nx, 1, ny))
    for xs, ys in (((1, 1), (1, ny)), ((nx, nx), (1, ny)), ((1, nx), (1, 1)),
                   ((1, nx), (ny, ny))):
        spps.gio.polyline(xs, ys)
    spps.gio.flush()
    first = end = len(spps.gio.lines)
    mx, my = spps.fl2int(1, 1)
    lx, ly = spps.fl2int(2, 2)
    length = int(math.sqrt(float(f32(f32(f32(f32(mx - lx) ** 2) + f32(f32(my - ly) ** 2))
                                     / f32(2)))))
    sizes = np.sqrt(((u * u).astype(f32) + (v * v).astype(f32)).astype(f32))
    largest = f32(sizes.max())
    if not largest > 0:
        _write(spps, 1 + 16384 // IS, 1 + 16384 // IS, "ZERO FIELD")
    else:
        scale = f32(f32(length) / largest)
        longest = f32(f32(length) + f32(0.01))
        for j in range(ny):
            for i in range(nx):
                mx, my = spps.fl2int(i + 1, j + 1)
                _arrow(spps, mx, my, max(1, mx + _ifix(f32(scale * u[j, i]))),
                       max(1, my + _ifix(f32(scale * v[j, i]))), longest)
        spps.gio.flush()
        end = len(spps.gio.lines)
        spps.gio.clip = False
        spps.gio._cache()
        _arrow(spps, 28768, 608, 28768 + length, 608, longest, _encode(largest))
        spps.gio.clip = True
        spps.gio._cache()
        _write(spps, 1 + (28768 + length // 2) // IS, 1 + (608 - 320) // IS,
               "MAXIMUM VECTOR")
    spps.plotif(0, 0, 2)
    spps.gio.flush()
    return Drawing(spps.gio.lines, spps.gio.texts, length, float(largest),
                   (XLT, x2, XLT, y2), slice(first, end))
