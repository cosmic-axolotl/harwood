"""plot's tasks that draw one vector: pcol, pcols, prow, prows, pvector, phistogram and
pradprof.

From pkg/plot/t_pcol.x, t_pcols.x, t_prow.x, t_prows.x, t_pvector.x, phistogram.x and
t_pradprof.x, in single precision as there. The axes, the marks and the lines are
core/plotgraph.py's, and pvector's samples core/examkeys.py's, whose routine is the same.

Where IRAF is wrong:

* pradprof measures the azimuth from the pixel to the centre, 180 degrees from what its help
  says; and of limits that go through 0 only the part before it is taken. Here they are
  as the help has them.
* pradprof's centring adds up the wrong pixels when the box is cut by an edge of the image.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
import re

import numpy as np

from . import advice
from .plotgraph import (
    EPSILONR,
    MARKERS,
    PLOT_TYPES,
    Curve,
    Plot,
    _plt_wcs,
    _strokes,
    fp_equalr,
    settled,
)

f32 = np.float32
TOL = f32(f32(10) * EPSILONR)
#: pradprof's MTYPES, in order: GMARK's names.
PATTERNS = ("solid", "dashed", "dotted", "dotdash")


def banner() -> str:
    """sysid's line."""
    from .iraffmt import cnvtime
    from .provenance import _version

    return f"harwood {_version()} {cnvtime()}"


def _nint(value) -> int:
    return int(math.floor(abs(float(value)) + 0.5)) * (1 if value >= 0 else -1)


def _marks(p: dict) -> tuple[str, float, str]:
    """init_marker, and its complaint."""
    marker = str(p["marker"])
    if not p["pointmode"]:
        return "box", 0.0, ""
    known = marker in MARKERS
    return (marker if known else "box", float(f32(p["szmarker"])),
            "" if known or marker in PLOT_TYPES
            else "Unrecognized marker type, using 'box'\n")


def _line_plot(x, y, p: dict, title: str, xlabel: str, xformat: str, whole, given,
               onto=None) -> Plot:
    """pc_draw_vector, pr_draw_vector and pv_draw_vector. `whole` is the window without
    limits, and given(a, b) says whether two limits are some."""
    scale = f32(15) if re.search("[HM]", xformat) else f32(1)
    window = [f32(f32(p["wx1"]) * scale), f32(f32(p["wx2"]) * scale), f32(p["wy1"]),
              f32(p["wy2"])]
    if not given(window[0], window[1]):
        window[:2] = whole[:2]
    if not given(window[2], window[3]):
        window[2:] = whole[2:]
    view = [f32(p[k]) for k in ("vx1", "vx2", "vy1", "vy2")]
    viewport = (tuple(float(v) for v in view)
                if f32(view[1] - view[0]) > TOL and f32(view[3] - view[2]) > TOL else None)
    window, xtran, ytran = settled(window if onto is None else onto,
                                   "log" if p["logx"] else "linear",
                                   "log" if p["logy"] else "linear", p)
    if onto is not None:
        window = onto                   # bhist's bins come down to the bottom of the old graph
    mark, size, err = _marks(p)
    plot = Plot([Curve(x, y)], tuple(float(w) for w in window), xtran, ytran, viewport,
                viewport is None and not p["fill"], title=title, xlabel=xlabel,
                ylabel=str(p["ylabel"]), xformat=xformat, pointmode=bool(p["pointmode"]),
                marker=str(p["marker"]), mark=mark, szmarker=size, err=err)
    plot.strokes = _strokes(plot)
    return plot


# ------------------------------------------------------------- pcol, pcols, prow, prows

def open2d(operand: str):
    """An image, or a plane of one, for average: the pixels, the header, and the lengths of
    its axes with the ones the section keeps and the ones it leaves out."""
    from . import images
    from .plotgraph import _section_parts

    spec = images.parse(operand)
    data, header = images.read(spec, keep_axes=True)
    data = np.asarray(data)
    full = list(data.shape[::-1])
    dropped = [i for i, part in enumerate(_section_parts(spec.section))
               if i < len(full) and re.fullmatch(r"[+-]?\d+", part)]
    kept = [i for i in range(len(full)) if i not in dropped]
    return data.reshape([full[i] for i in kept][::-1]), header, (full, kept, dropped)


def average(data, header, axes, axis: int, first: int, last: int, wcs: str):
    """plt_gcols (axis 2) and plt_grows (axis 1): the coordinate along the axis and the mean of
    the columns or rows, with the axis's label and format."""
    data = np.asarray(data, f32)
    first, last = min(first, last), max(first, last)
    count = f32(last - first + 1)
    if axis == 2:
        block = data[:, first - 1:last]
        y = (np.add.accumulate(block, axis=1, dtype=f32)[:, -1] / count).astype(f32)
    else:
        block = data[first - 1:last]
        y = (np.add.accumulate(block, axis=0, dtype=f32)[-1] / count).astype(f32)
    full, kept, dropped = axes
    full = list(full)
    # _plt_wcs takes the coordinates at the middle of the other axis, and here it is the
    # middle of the columns or rows
    full[kept[2 - axis]] = first + last - 1
    x, label, xformat = _plt_wcs(header, full, kept, dropped, axis, len(y), wcs)
    return x, y, label, xformat


def section(x, y, p: dict, image: str, name: str, label: str, xformat: str,
            onto=None) -> Plot:
    """pc_draw_vector and pr_draw_vector: `name` is "column 5", or "rows 3 to 8"."""
    if p["xformat"] != "wcsformat":
        xformat = str(p["xformat"])
    xlabel = label if p["xlabel"] == "wcslabel" else str(p["xlabel"])
    title = f"{image}: {name}" if p["title"] == "imtitle" else str(p["title"])
    return _line_plot(x, y, p, title, xlabel, xformat, [x[0], x[-1], y.min(), y.max()],
                      lambda a, b: f32(b - a) >= TOL, onto)


# ------------------------------------------------------------- pvector

def bounds(xc, yc, length, theta, nx: int, ny: int):
    """pv_get_bound: the ends of a vector given by its centre, length and angle, no further
    than the edges of the image."""
    rad = f32(57.29577951308232)
    xc, yc, theta = f32(xc), f32(yc), f32(theta)
    if length is None:
        half = f32(f32(math.sqrt(float(f32(nx * nx + ny * ny)))) / f32(2))
    else:
        half = f32(f32(length) / f32(2))
    angle = float(f32(theta / rad))
    dx, dy = f32(math.cos(angle)), f32(math.sin(angle))
    x1, y1 = f32(xc - f32(dx * half)), f32(yc - f32(dy * half))
    x2, y2 = f32(xc + f32(dx * half)), f32(yc + f32(dy * half))

    def out(x, y):
        return x < 1 or x > nx or y < 1 or y > ny

    if out(x2, y2):
        x2, y2 = _limit(xc, yc, theta, nx, ny)
    if out(x1, y1):
        back = f32(theta + f32(180))
        x1, y1 = _limit(xc, yc, f32(back - f32(360)) if back > 360 else back, nx, ny)
    return x1, y1, x2, y2


def _limit(x1, y1, theta, nx: int, ny: int):
    """pv_limits: where a line at that angle leaves the image."""
    for angle, x, y in ((0, nx, y1), (90, x1, ny), (180, 1, y1), (270, x1, 1), (360, nx, y1)):
        if fp_equalr(theta, angle):
            return f32(x), f32(y)
    slope = f32(math.tan(float(f32(theta / f32(57.29577951308232)))))
    up = theta < 180
    edge = f32(ny) if up else f32(1)
    x = f32(f32(f32(edge - y1) / slope) + x1)
    if x > nx or x < 1:
        x = f32(nx) if theta < 90 or theta >= 270 else f32(1)
        return x, f32(y1 + f32(f32(x - x1) * slope))
    return x, edge


def sampled(data, x1, y1, x2, y2, width: int, boundary: str, constant: float):
    """The vector's points and means, and its ends, kept within the image."""
    from . import examkeys

    data = np.atleast_2d(np.asarray(data, f32))
    return examkeys.vector(data, "v", x1, y1, x2, y2, width, boundary, constant)


def between(ends, width: int) -> tuple[str, str]:
    from .iraffmt import printf

    x1, y1, x2, y2 = (printf(v, "f", 1) for v in ends)
    return f"{x1},{y1} to {x2},{y2}", f"width: {width}"


def vector(x, y, p: dict, image: str, ends, width: int, onto=None) -> Plot:
    """pv_draw_vector."""
    title = str(p["title"])
    if title == "imtitle":
        title = f"{image}: vector {' '.join(between(ends, width))}"
    return _line_plot(x, y, p, f"{banner()}\n{title}", str(p["xlabel"]), "",
                      [f32(1), f32(len(x)), y.min(), y.max()],
                      lambda a, b: abs(f32(b - a)) >= TOL, onto)


# ------------------------------------------------------------- phistogram

def read_values(lines) -> np.ndarray:
    """ph_gdata: the number a line begins with; one that begins with none is passed over."""
    from .plotgraph import _lexnum_number

    out = []
    for line in lines:
        got = _lexnum_number(line if line.endswith("\n") else line + "\n", 0)
        if got is not None and got[0] == got[0]:
            out.append(got[0])
    return np.array(out, f32)


class Histogram:
    """core/histogram.py's, with phistogram's way of going from a width to a number of bins:
    one more when they do not reach z2. `flat` when the data have no range."""

    def __init__(self, values, integer: bool, z1, z2, binwidth, nbins: int, autoscale: bool,
                 top_closed: bool, kind: str) -> None:
        from .histogram import histogram as binned

        self.kind = kind
        if binwidth is not None:
            low = f32(values.min() if z1 is None else z1)
            high = f32(values.max() if z2 is None else z2)
            z1, z2, width = min(low, high), max(low, high), f32(binwidth)
            nbins = _nint(f32(f32(z2 - z1) / width))
            if f32(z1 + f32(f32(nbins) * width)) < z2:
                nbins += 1
            z2 = f32(z1 + f32(f32(nbins) * width))
        made = binned(values, integer, z1, z2, None, nbins, autoscale, top_closed, kind)
        self.flat = made is None
        if made is not None:
            self.centres, self.counts, z1, z2, self.nbins, dz = made
            self.z1, self.z2, self.dz = f32(z1), f32(z2), f32(dz)

    def listed(self) -> list[str]:
        from .iraffmt import g

        return [f"{g(float(z))} {int(n)}"
                for z, n in zip(self.centres, self.counts, strict=True)]

    def title(self, source: str, about: str) -> str:
        from .iraffmt import g

        name = {"normal": "Histogram", "cumulative": "Cumulative histogram",
                "difference": "Difference histogram",
                "second_difference": "Second difference histogram"}[self.kind]
        return (f"{banner()}\n{name} of {source}  {about}\nFrom z1={g(float(self.z1))} to "
                f"z2={g(float(self.z2))}, nbins={self.nbins}, width={g(float(self.dz))}")


def histogram(h: Histogram, p: dict, source: str, about: str, onto=None) -> Plot:
    """ph_plot."""
    y = h.counts.astype(f32)
    window = [h.z1 if p["wx1"] is None else f32(p["wx1"]),
              h.z2 if p["wx2"] is None else f32(p["wx2"]),
              f32(0) if p["wy1"] is None else f32(p["wy1"]),
              y.max() if p["wy2"] is None else f32(p["wy2"])]
    plot = _boxed(window, p, h.title(source, about) if p["title"] == "imtitle"
                  else str(p["title"]))
    n, z1, z2 = h.nbins, h.z1, h.z2
    if p["plot_type"] == "line":
        half = f32(h.dz / f32(2))
        x1, x2 = f32(z1 + half), f32(z2 - half)
        dx = f32(f32(x2 - x1) / f32(n - 1)) if n > 1 else f32(0)
        x = (np.arange(n, dtype=f32) * dx + x1).astype(f32)
        plot.curves = [Curve(x, y)]
    else:
        bottom = f32((plot.window if onto is None else onto)[2])
        dx = f32(f32(z2 - z1) / f32(n))
        left = (z1 + (dx * np.arange(n, dtype=f32)).astype(f32)).astype(f32)
        xs, ys = [z1, z1, f32(z1 + dx)], [bottom, y[0], y[0]]
        for i in range(1, n):
            xs.append(left[i])
            ys.append(y[i])
            if p["plot_type"] == "fullbox":
                # the pen lifts and comes back up the side of the bin
                xs += [np.nan, left[i], left[i]]
                ys += [np.nan, bottom, y[i]]
            xs.append(f32(left[i] + dx))
            ys.append(y[i])
        xs.append(f32(left[-1] + dx))
        ys.append(bottom)
        plot.curves = [Curve(np.array(xs, f32), np.array(ys, f32))]
    plot.curves[0].ltype = PATTERNS.index(p["pattern"]) + 1
    plot.strokes = _strokes(plot)
    return plot


def _boxed(window, p: dict, title: str) -> Plot:
    """The axes as phistogram and pradprof set them."""
    xtran, ytran = "log" if p["logx"] else "linear", "log" if p["logy"] else "linear"
    if p["box"]:
        window, xtran, ytran = settled(window, xtran, ytran, p)
    view = tuple(float(f32(p[k])) for k in ("vx1", "vx2", "vy1", "vy2"))
    return Plot([], tuple(float(w) for w in window), xtran, ytran,
                None if view == (0.0, 1.0, 0.0, 1.0) else view, not p["fill"],
                bool(p["box"]), bool(p["ticklabels"]), title, str(p["xlabel"]),
                str(p["ylabel"]))


# ------------------------------------------------------------- pradprof

def _cut(at, half: int, size: int) -> tuple[int, int]:
    """The pixels of a box about a place, in the image."""
    low = int(f32(max(f32(at - f32(half)), f32(1)) + f32(0.5)))
    high = int(f32(min(f32(at + f32(half)), f32(size)) + f32(0.5)))
    if high < low or low > size or high < 1:
        advice.fail(f"the star at {float(at):g} is outside the image",
                    f"along that axis it has {size} pixels")
    return low, high


def centre(data, x, y, box: int):
    """rp_cntr: the centroids of what is above the mean in the box's marginals, twice."""
    from .implot import _aavg

    ny, nx = data.shape
    half = (box - 1) // 2
    x, y = f32(x), f32(y)
    for turn in range(2):
        x1, x2 = _cut(x, half, nx)
        y1, y2 = _cut(y, half, ny)
        block = data[y1 - 1:y2, x1 - 1:x2].astype(f32)
        found = []
        for sums, start in ((np.add.accumulate(block, axis=0, dtype=f32)[-1], x1),
                            (np.add.accumulate(block, axis=1, dtype=f32)[:, -1], y1)):
            mean = f32(_aavg(sums)[0])
            above = (sums - mean).astype(f32)
            at = np.flatnonzero(sums > mean)
            if not at.size:
                advice.fail("there is nothing above the sky to centre on",
                            "point at a star, or give --no-center")
            top = np.add.accumulate((at.astype(f32) * above[at]).astype(f32), dtype=f32)[-1]
            under = np.add.accumulate(above[at], dtype=f32)[-1]
            found.append(f32(f32(top / under) + f32(start)))
        if turn == 0 and (abs(f32(found[0] - x)) > 1 or abs(f32(found[1] - y)) > 1):
            x, y = found
    return found[0], found[1]


def radial(data, xc, yc, radius: float, az1: float, az2: float):
    """rp_radius and rp_vectors: the distance and the value of each pixel, line by line, with
    the azimuth between the limits, from x towards y."""
    ny, nx = data.shape
    xc, yc, reach = f32(xc), f32(yc), f32(radius)
    half = _nint(f32(reach + f32(1)))
    x1, x2 = _cut(xc, half, nx)
    y1, y2 = _cut(yc, half, ny)
    block = data[y1 - 1:y2, x1 - 1:x2].astype(f32)
    j = np.arange(1, x2 - x1 + 2, dtype=f32)
    i = np.arange(1, y2 - y1 + 2, dtype=f32)
    dx = (f32(f32(xc - f32(x1)) + f32(1)) - j).astype(f32)
    dy = (f32(f32(yc - f32(y1)) + f32(1)) - i).astype(f32)
    r2 = ((dx ** 2).astype(f32)[None, :] + (dy ** 2).astype(f32)[:, None]).astype(f32)
    keep = r2 <= f32(reach * reach)
    low, high = min(az1, az2), max(az1, az2)
    if high - low < 360:
        angle = np.degrees(np.arctan2(-dy[:, None], -dx[None, :]))
        keep &= np.mod(angle - low + 1e-4, 360) <= high - low + 2e-4
    return np.sqrt(r2[keep]).astype(f32), block[keep]


def radial_list(image: str, xc, yc, az1, az2, radius, value) -> list[str]:
    """rp_rlist."""
    from .iraffmt import g, printf

    return [f"# [{image}]   xcntr:{printf(float(xc), 'f', 2):>7}   "
            f"ycntr:{printf(float(yc), 'f', 2):>7}",
            f"# az1:{printf(min(az1, az2), 'f', 2):>7}   "
            f"az2:{printf(max(az1, az2), 'f', 2):>7}",
            *(f"{printf(float(r), 'f', 2):>7}   {g(float(v))}"
              for r, v in zip(radius, value, strict=True))]


def _mark_named(name: str) -> str:
    """strdic: a name, or the beginning of only one; the box for any other."""
    if name in MARKERS:
        return name
    like = [m for m in MARKERS if name and m.startswith(name)]
    return like[0] if len(like) == 1 else "box"


def radial_plot(x, y, p: dict, image: str, xc, yc) -> Plot:
    """rp_graph: a tenth of the data's range more on each side that is not given."""
    from .iraffmt import printf

    window = []
    for values, names in ((x, ("wx1", "wx2")), (y, ("wy1", "wy2"))):
        given = [p[n] for n in names]
        ends = [f32(end) if limit is None else f32(limit)
                for limit, end in zip(given, (values.min(), values.max()), strict=True)]
        room = f32(f32(0.1) * f32(ends[1] - ends[0]))
        window += [f32(ends[0] - room) if given[0] is None else ends[0],
                   f32(ends[1] + room) if given[1] is None else ends[1]]
    title = str(p["title"])
    if title == "imtitle":
        title = (f"Radial Plot of {image} at [{printf(float(xc), 'f', 2)},"
                 f"{printf(float(yc), 'f', 2)}] az=[{printf(p['az1'], 'f', 1)},"
                 f"{printf(p['az2'], 'f', 1)}]")
    plot = _boxed(window, p, f"{banner()}\n{title}")
    plot.curves = [Curve(x, y)]
    plot.pointmode, plot.marker = bool(p["pointmode"]), "line"
    if plot.pointmode:
        plot.mark = _mark_named(str(p["marker"]))
        plot.szmarker = 0.0 if plot.mark == "point" else float(f32(p["szmarker"]))
    plot.strokes = _strokes(plot)
    return plot
