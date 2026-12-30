"""IRAF's polyphot and polymark: the light inside polygons.

From apphot/polyphot of iraf-community 2.18 (apyfit.x, apyget.x, apynextobj.x,
apycoords.x, apycenter.x, apyshift.x, apyphot.x, apmkpylist.x, apywrite.x). A
line of the image is cut where the polygon crosses the middle of it, and the
stretches inside are summed with the fraction of each end pixel; the first and
last lines count for the fraction of their height the polygon reaches. So the
area is IRAF's approximation, not the exact one, and a polygon that does not
reach the middle of any line has none.

What IRAF does by mistake and this does not: `:m` and `:n` say there is no
polygon list when there is one; a flux below the sky gets for its error
whatever was in memory; and the keys that draw a polygon are deaf when they
come from a file.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import apphot, photsession
from .apphot_text import fprintf

f32 = np.float32
HALF = f32(0.5)
OK, NOPOLYGON, OUTOFBOUNDS, NOPIX, NOSKYMODE, BADDATA = 0, 801, 802, 803, 804, 805


def _sum(a) -> np.float32:
    return np.add.accumulate(a, dtype=f32)[-1]


@dataclass
class Polygon:
    """Its vertices, not repeating the first; where their mean was in the
    file, and where the centre is now."""

    x: np.ndarray
    y: np.ndarray
    number: int = 1
    xmean: float = 0.0
    ymean: float = 0.0
    xc: float = 0.0
    yc: float = 0.0
    #: The smallest radius of a sky annulus that clears it.
    minrad: float = 0.0

    @classmethod
    def of(cls, vertices, number: int = 1) -> Polygon:
        x = np.array([v[0] for v in vertices], dtype=f32)
        y = np.array([v[1] for v in vertices], dtype=f32)
        xc, yc = f32(_sum(x) / f32(x.size)), f32(_sum(y) / f32(y.size))
        r2 = ((x - xc) ** 2 + (y - yc) ** 2).max()
        return cls(x, y, number, xc, yc, xc, yc, f32(f32(math.sqrt(r2)) + f32(1.1)))

    def moved(self, x, y) -> Polygon:
        """aaddkr of the shift: the same polygon about another centre."""
        x, y = f32(x), f32(y)
        return Polygon(self.x + f32(x - self.xc), self.y + f32(y - self.yc), self.number,
                       self.xmean, self.ymean, x, y, self.minrad)


@dataclass
class Sum:
    ier: int = NOPOLYGON
    flux: float = math.nan              #: of everything inside, sky and all
    area: float = 0.0
    net: float = math.nan
    mag: float = math.nan
    merr: float = math.nan
    #: From the image's own variance, and the DQ bits of the pixels inside.
    variance: float | None = None
    dq: int | None = None


# ------------------------------------------------------------------ the lists


def _blocks(path) -> list[list[tuple[float, float]]]:
    """Pairs of numbers, in blocks ended by a line with a semicolon."""
    blocks, block = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text.startswith(";"):
            blocks.append(block)
            block = []
            continue
        words = text.replace(",", " ").split()
        try:
            block.append((float(words[0]), float(words[1])))
        except (IndexError, ValueError):
            continue
    return [*blocks, block] if block else blocks


def read_polygons(path) -> list[Polygon]:
    """A vertex a line, x and y counted from 1, and a semicolon after each
    polygon. One of fewer than three vertices is none, and is not counted."""
    found = []
    for block in _blocks(path):
        if len(block) >= 3:
            found.append(Polygon.of(block, len(found) + 1))
    return found


def read_groups(path) -> list[list[tuple[float, float]]]:
    """A list of centres: polymark's, whose semicolons go on to the next
    polygon, or any other of harwood's or IRAF's, all for the same one."""
    text = Path(path).read_text(encoding="utf-8")
    if any(line.strip().startswith(";") for line in text.splitlines()):
        return _blocks(path)
    from . import catalog

    x, y = catalog.coordinates(catalog.read(path), path)
    return [[(float(a), float(b)) for a, b in zip(x, y, strict=True)]]


def objects(polygons: list[Polygon], groups=None) -> list[Polygon]:
    """ap_ynextobj: what there is to measure, in order -- each polygon where
    it is, or about each of the centres of its group."""
    if groups is None:
        return list(polygons)
    return [polygon.moved(x, y) for polygon, group in zip(polygons, groups, strict=False)
            for x, y in group]


# ----------------------------------------------------------------- the light


def crossings(x, y, lx, ld) -> list[np.float32]:
    """ap_yclip: where the line of the image at height ld meets the closed
    polygon, two for each stretch inside it."""
    nver = len(x)
    cross: list = []
    slope: list = []
    count = {"+": 0, "0": 0, "-": 0}

    def add(at, s):
        cross.append(at)
        slope.append(s)
        count["-" if s < 0 else "+" if s > 0 else "0"] += 1

    collinear = False
    u1 = f32(lx * f32(ld - y[0]))
    for i in range(1, nver):
        u2 = f32(lx * f32(ld - y[i]))
        if f32(u1 * u2) > 0:
            collinear = False
        elif u1 != 0 and u2 != 0:
            dy, dx = f32(y[i - 1] - y[i]), f32(x[i - 1] - x[i])
            dd = f32(f32(x[i - 1] * y[i]) - f32(y[i - 1] * x[i]))
            add(f32(f32(lx * f32(f32(dx * ld) - dd)) / f32(dy * lx)), f32(-dy))
            collinear = False
        elif u1 == 0 and u2 == 0:
            if collinear:
                # The side goes on along the line: only its far end counts.
                cross[-1] = x[i]
                slope[-1] = f32(0)
                count["0"] += 1
            else:
                add(x[i - 1], f32(y[0] - y[nver - 2]) if i == 1 else f32(y[i - 1] - y[i - 2]))
                add(x[i], f32(0))
            collinear = True
        elif u1 != 0:
            # The line meets a vertex.
            after = 1 if i == nver - 1 else i + 1
            dy = f32(y[after] - y[i])
            if dy != 0:
                add(x[i], f32(y[i] - y[i - 1]))
            if f32(dy * f32(y[i - 1] - y[i])) > 0:
                add(x[i], dy)
            collinear = False
        else:
            collinear = False
        u1 = u2

    if collinear and slope[0] == 0:
        cross[0], slope[0] = cross[-2], slope[-2]
        del cross[-2:], slope[-2:]
        count["0"] -= 2
    if not cross or 0 in (count["0"], count["+"], count["-"]):
        return cross
    return _collinear(cross, slope)


def _collinear(cross, slope):
    """The end of ap_yclip, for sides that lie along the line: its ranges
    turned to begin at an end of the polygon, and the points they lack."""
    n = len(cross)
    values = np.array(cross)
    imin, imax = int(values.argmin()), int(values.argmax())
    u1 = f32(cross[min(imin, imax)] - cross[0])
    u2 = f32(cross[-1] - cross[max(imin, imax)])
    if (u1 >= 0 and u2 > 0) or (u1 > 0 and u2 >= 0) or (u1 == u2 and imax > imin):
        while imax + 1 < n and cross[imax + 1] == cross[imax]:
            imax += 1
        while imin - 1 >= 0 and cross[imin - 1] == cross[imin]:
            imin -= 1
    if (u1 <= 0 and u2 < 0) or (u1 < 0 and u2 <= 0) or (u1 == u2 and imax < imin):
        while imin + 1 < n and cross[imin + 1] == cross[imin]:
            imin += 1
        while imax - 1 >= 0 and cross[imax - 1] == cross[imax]:
            imax -= 1
    first, second = min(imin, imax), max(imin, imax)
    if first != second and not (first == 0 and second == n - 1):
        # What lies between the two is left where it was, as IRAF leaves it.
        old, tilt = list(cross), list(slope)
        for k in range(first + 1):
            cross[n - first - 1 + k], slope[n - first - 1 + k] = old[k], tilt[k]
        for k in range(second, n):
            cross[k - first - 1], slope[k - first - 1] = old[k], tilt[k]
    more = []
    i = 0
    while i <= n - 3:
        if slope[i] * slope[i + 2] > 0:
            i += 2
            continue
        more.append(cross[i + 1])
        j = i + 3
        while j < n and not slope[i] * slope[j] > 0:
            more.append(cross[j - 1])
            j += 1
        i = j
    return cross + more


def coverage(shape, polygon: Polygon):
    """The part of each pixel inside the polygon, as ap_yyfit counts it: the
    code, the first line and column (from 1) and the parts, in a box."""
    ny, nx = shape
    x, y = np.append(polygon.x, polygon.x[0]), np.append(polygon.y, polygon.y[0])
    right, top = f32(nx + 0.5), f32(ny + 0.5)
    ymin, ymax = y.min(), y.max()
    off = x.min() < 0.5 or x.max() > right or ymin < 0.5 or ymax > top
    ymin, ymax = max(HALF, min(top, ymin)), min(top, max(HALF, ymax))
    first, last = min(int(ymin + HALF), ny), min(int(ymax + HALF), ny)
    c1 = min(int(max(HALF, min(right, x.min())) + HALF), nx)
    c2 = min(int(min(right, max(HALF, x.max())) + HALF), nx)
    part = np.zeros((last - first + 1, c2 - c1 + 1))
    lx = f32(right - HALF)
    for i in range(first, last + 1):
        ld = min(i + 1, last) if ymin > i else max(i - 1, first) if ymax < i else i
        cross = np.sort(np.array(crossings(x, y, lx, f32(ld)), dtype=f32))
        height = float(f32(min(f32(i + 0.5), ymax) - max(f32(i - 0.5), ymin)))
        for a, b in zip(cross[::2], cross[1::2], strict=False):
            a, b = min(right, max(HALF, a)), min(right, max(HALF, b))
            k = np.arange(min(int(a + HALF), nx), min(int(b + HALF), nx) + 1)
            wide = (np.minimum((k + 0.5).astype(f32), b)
                    - np.maximum((k - 0.5).astype(f32), a)).astype(np.float64)
            part[i - first, k - c1] += wide * height
    ier = NOPIX if part.sum() <= 0 else OUTOFBOUNDS if off else OK
    return ier, first, c1, part


def measure(data, polygon: Polygon | None, sky: apphot.Sky, zmag: float,
            dpars: apphot.DataPars, variance=None, quality=None) -> Sum:
    """ap_yfit: the light inside the polygon, less the sky under it."""
    if polygon is None:
        return Sum()
    ier, line, column, part = coverage(data.shape, polygon)
    if ier == NOPIX:
        return Sum(NOPIX, 0.0, 0.0)
    inside = (slice(line - 1, line - 1 + part.shape[0]),
              slice(column - 1, column - 1 + part.shape[1]))
    box = np.asarray(data[inside], dtype=f32).astype(np.float64)
    pixels = box[part != 0]
    out = Sum(ier, float((part * box).sum()), float(part.sum()))
    if variance is not None:
        out.variance = float((part ** 2 * np.asarray(variance[inside], np.float64)).sum())
    if quality is not None:
        out.dq = int(np.bitwise_or.reduce(np.asarray(quality[inside])[part != 0]
                                          .astype(np.int64)))
    low = -np.inf if dpars.datamin is None else dpars.datamin
    high = np.inf if dpars.datamax is None else dpars.datamax
    bad = bool(((pixels < low) | (pixels > high) | ~np.isfinite(pixels)).any())
    if not math.isfinite(sky.value):
        out.ier = NOSKYMODE
        return out
    out.net = out.flux - sky.value * out.area
    if bad:
        out.ier = BADDATA
        return out
    flux, mag, merr = (np.full(1, np.nan) for _ in range(3))
    apphot._fill_magnitudes(flux, mag, merr, [out.flux], [out.area], 1, sky, zmag, dpars)
    out.mag, out.merr = float(mag[0]), float(merr[0])
    return out


# --------------------------------------------------------------- by the cursor


@dataclass
class Row:
    id: int
    lid: int
    xinit: float
    yinit: float
    center: apphot.Center
    sky: apphot.Sky
    polygon: Polygon | None
    sum: Sum
    #: The parameters it was measured with, by their names in IRAF's file.
    pars: dict = field(default_factory=dict)


def _path(polygon: Polygon, label: str = ""):
    from . import display

    points = [(float(a), float(b)) for a, b in zip(polygon.x, polygon.y, strict=True)]
    return display.Marker(float(polygon.xc), float(polygon.yc), "path", label=label,
                          colour="accent", tag="phot", points=(*points, points[0]))


class _Drawing:
    """The g key: a vertex at each space bar, until q."""

    def _start(self) -> None:
        self.vertices: list | None = []
        self.messages.append("Mark polygon vertex [space=mark,q=quit].")

    def _vertex(self, key: str, wx: float, wy: float) -> Polygon | None:
        """ap_ymkpoly takes any key but q for a vertex."""
        if key != "q":
            self.vertices.append((wx, wy))
            return None
        vertices, self.vertices = self.vertices, None
        if len(vertices) < 3:
            self.messages.append("The polygon has fewer than 3 vertices")
            return None
        return Polygon.of(vertices)


class Session(_Drawing, photsession.Session):
    """polyphot's keys (apyphot.x)."""

    HELP = [("g", "draw a polygon: space at each vertex, q ends"),
            ("space", "the polygon at the cursor: centre, sky and magnitude, written"),
            ("f", "the same, not written"),
            ("j", "the same where the polygon is, written"), ("h", "the same, not written"),
            ("c", "centre it at the cursor"), ("t", "sky at the cursor"),
            ("s", "sky around the polygon"),
            ("a", "average the sky over several positions: t each, q ends"),
            ("p", "magnitude with the sky as it is"), ("o", "the same, written"),
            ("m", "move to the next of the list"), ("n", "measure the next"),
            ("l", "measure all the rest"), ("r", "rewind the list"),
            ("e", "the last errors"), ("q", "quit"),
            (":m N  :n N", "move to, measure number N"),
            (":name value", "set a parameter: :annulus 12, :zmag 25")]

    def __init__(self, data, dpars, cpars, spars, zmag, listed, cursor=None, skyfile=None,
                 variance=None, quality=None):
        super().__init__(data, dpars, cpars, spars, [], zmag,
                         [(float(p.xc), float(p.yc)) for p in listed], "polyphot", cursor,
                         skyfile)
        self.listed, self.variance, self.quality = listed, variance, quality
        self.polygon: Polygon | None = None
        self.sum = Sum()
        self.vertices = None
        self._init = (math.nan, math.nan)

    def _center(self, x, y) -> None:
        """ap_ycenter: the polygon goes with its centre."""
        self._init = (float(x), float(y))
        if self.polygon is None:
            self.center = apphot.Center(math.nan, math.nan, ier=apphot.CTR_NOAREA)
            return
        self.center = apphot.center(self.data, float(x), float(y), self.cpars, self.dpars)
        self.polygon = self.polygon.moved(self.center.x, self.center.y)
        self.new_center = False

    def _light(self) -> None:
        self.sum = measure(self.data, self.polygon, self.sky, self.zmag, self.dpars,
                           self.variance, self.quality)

    def _write(self, lid: int) -> None:
        self.rows.append(Row(self.stid, lid, *self._init, self.center, self.sky,
                             self.polygon, self.sum, self.parameters()))
        self.stid += 1

    def _sky_there(self) -> None:
        if self.polygon is None:
            self.sky = apphot.Sky(ier=apphot.SKY_NOSKYAREA)
            return
        at = (float(self.polygon.xc), float(self.polygon.yc))
        if self.new_sky or at != self.sky_at:
            self._fit_sky(*at)
        self.new_sky = False

    def key(self, key: str, wx: float = 0.0, wy: float = 0.0) -> None:
        if self.pending_average is not None:
            self._average(key, wx, wy)
            return
        if self.vertices is not None:
            polygon = self._vertex(key, wx, wy)
            if polygon is not None:
                self.polygon, self.newlist = polygon, False
                self.new_center = self.new_sky = True
            return
        if self.polygon is not None:
            self.xlist, self.ylist = float(self.polygon.xc), float(self.polygon.yc)
        moved, wx, wy = self._moved(wx, wy)
        if moved:
            self.new_center = self.new_sky = True
        self.wx, self.wy = wx, wy
        if key == "q":
            self.done = True
        elif key == "g":
            self._start()
        elif key == "e":
            codes = (self.center.ier, self.sky.ier, self.sum.ier)
            self.messages.append("; ".join(apphot.MESSAGES.get(c, "") for c in codes if c)
                                 or "No errors")
        elif key == "r":
            self.ltid = 0
        elif key in ("m", "n"):
            self._next(self.ltid + 1, measure=key == "n")
        elif key == "l":
            for number in range(self.ltid + 1, len(self.listed) + 1):
                self._next(number, measure=True)
        elif key == "c":
            if self.new_center:
                self._center(wx, wy)
        elif key == "t":
            if self.new_sky or (wx, wy) != self.sky_at:
                self._fit_sky(wx, wy)
            self.new_sky = False
        elif key == "a":
            self.pending_average = []
            self.messages.append("Measure sky around several cursor positions "
                                 "(t=measure, q=quit)")
        elif key == "s":
            self._sky_there()
        elif key in ("p", "o", "f", " ", "h", "j"):
            if self.new_center:
                if key in ("h", "j") and self.polygon is not None:
                    self._center(self.polygon.xc, self.polygon.yc)
                else:
                    self._center(wx, wy)
            if key not in ("p", "o"):
                self._sky_there()
            self._light()
            if key in ("o", " ", "j"):
                self._write(self.ltid if self.newlist else 0)
        else:
            self.messages.append("Unknown or ambiguous keystroke command")

    def _next(self, number: int, measure: bool) -> None:
        if not self._fetch(number):
            return
        self.polygon = self.listed[number - 1]
        self.new_center = self.new_sky = True
        if measure:
            self._center(self.polygon.xc, self.polygon.yc)
            self._sky_there()
            self._light()
            self._write(number)

    def drawn(self, rows):
        marks = [_path(r.polygon, str(r.id)) for r in rows if r.polygon is not None]
        said = [f"{r.id}: x={r.center.x:.2f} y={r.center.y:.2f} sky={r.sky.value:.2f} "
                f"mag={r.sum.mag:.3f}" + (f"  ({apphot.MESSAGES[r.sum.ier]})"
                                          if r.sum.ier else "") for r in rows]
        return marks, said


@dataclass
class Marking(_Drawing):
    """polymark's keys (apmkpylist.x): polygons drawn, and centres for them."""

    listed: list[Polygon] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    done: bool = False

    task = "polymark"
    HELP = [("g", "draw a polygon: space at each vertex, q ends"),
            ("space", "write it, and the cursor as a centre for it"),
            ("f", "show it at the cursor"), ("m", "show the next of the list"),
            ("l", "show all the rest"), ("r", "rewind the list"),
            (":m N", "show number N"), ("q", "quit")]

    def __post_init__(self) -> None:
        self.vertices = None
        self.polygon: Polygon | None = None
        self.new = False
        self.first = True
        self.ltid = 0
        self.polygons = self.coords = ""            # what goes to the two files
        self.npolygons = self.ncoords = 0
        self.rows: list = []                        # what the window has to draw

    def key(self, key: str, wx: float = 0.0, wy: float = 0.0) -> None:
        if self.vertices is not None:
            polygon = self._vertex(key, wx, wy)
            if self.vertices is None:
                self.polygon, self.new = polygon, polygon is not None
            return
        if key == "q":
            self.done = True
        elif key == "g":
            self._start()
        elif key == "r":
            self.ltid = 0
        elif key == "m":
            self._show(self.ltid + 1)
        elif key == "l":
            while self.ltid < len(self.listed):
                self._show(self.ltid + 1)
        elif key in ("f", " "):
            if self.polygon is None:
                self.messages.append("The polygon is undefined")
                return
            if key == " ":
                self._write(wx, wy)
            self.rows.append(self.polygon.moved(wx, wy))
        else:
            self.messages.append("Unknown or ambiguous keystroke command")

    def colon(self, text: str) -> None:
        name, _, rest = text.strip().lstrip(":").strip().partition(" ")
        if name == "m":
            self._show(int(rest) if rest.strip() else self.ltid + 1)
        else:
            self.messages.append(f"Unknown or ambiguous colon command ':{name}'")

    def _show(self, number: int) -> None:
        if not 1 <= number <= len(self.listed):
            self.messages.append("End of polygon list, use r key to rewind" if self.listed
                                 else "The polygon list is undefined")
            return
        self.ltid = number
        self.rows.append(self.listed[number - 1])

    def _write(self, wx: float, wy: float) -> None:
        """ap_ywrite: the polygon once, and a centre every time."""
        if self.new:
            if not self.first:
                self.coords += ";\n"
            for x, y in zip(self.polygon.x, self.polygon.y, strict=True):
                self.polygons += fprintf("%g  %g\n", float(x), float(y))
            self.polygons += ";\n"
            self.npolygons += 1
            self.new = self.first = False
        self.coords += fprintf("%g  %g\n", float(f32(wx)), float(f32(wy)))
        self.ncoords += 1

    def drawn(self, rows):
        return [_path(p) for p in rows], []
