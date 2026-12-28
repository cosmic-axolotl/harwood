"""pexamine without a window: a photometry catalogue looked at and edited with two cursors,
one on a plot of its columns and one on the image it was measured on.

A `Session` takes one key at a time (`feed`), keeps what IRAF would have printed in `out`
and every plot it would have drawn in `frames`, and says at the end (`flags`) which stars are
deleted. The window, a cursor file and the tests drive the same code.

What IRAF does and harwood does not:

* With first_star over 1 IRAF counts the deletions from the first record of the file, and
  so deletes other stars than the ones marked. Here they are the ones marked.
* Stars past max_nstars, which were never shown, are left out of IRAF's output. Here they
  are kept: nobody deleted them.
* A FITS table's INDEF reaches IRAF as a NaN, which its search for the nearest star takes
  for the nearest of all: d and o go to the last such star. Here INDEF is no position.
* Double precision columns of a table are read; IRAF leaves them all INDEF.
* r, s and c on a star with the same x (or y) as the last one draw nothing new in IRAF, and
  b moves the centre of the next radial plot to its first corner. Neither does here.
* o on the image says "Star not found" when it has found it and the plot is not x-y.
* The histogram takes round and fill from its own parameters, not from xyplot's.
* A deleted star is not on the plot, so the plot's cursor does not find it.
* surfplot's floor and ceiling given the wrong way round are exchanged; :grid says its value;
  the l listing numbers an array's values; two messages name the right column.

Translated from IRAF's noao/digiphot/ptools/pexamine, Copyright (c) 1986 Association of
Universities for Research in Astronomy Inc.; see LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import advice, iraffmt, plotgraph, ptables, ptools
from .ptools import CatalogError

f32 = np.float32
INDEF = f32(1.6e38)
GOOD, DELETE, MARK = 0, 1, 2
SZCOLNAME, MAXNCOLS = 19, 20

DAOPHOT = ["GROUP", "ID", "XCENTER", "YCENTER", "MSKY", "STDEV", "MAG", "MERR", "NITER",
           "CHI", "SHARPNESS", "ROUNDNESS"]
APPHOT = ["ID", "XCENTER", "YCENTER", "MSKY", "STDEV", "MAG", "MERR"]
PLOTS = ("xyplot", "histplot", "radplot", "surfplot", "cntrplot")
MARKERS = ("point", "box", "plus", "cross", "circle", "hline", "vline", "diamond")
#: The deletions' crosses: gmark's size 2.
CROSS = 2.0

_AXES = {"box": True, "ticklabels": True, "majrx": 5, "minrx": 5, "majry": 5, "minry": 5,
         "round": False, "fill": True, "banner": True}
_LIMITS = {"x1": None, "x2": None, "y1": None, "y2": None}
_MARKS = {"marker": "box", "szmarker": 1.0, "logx": False, "logy": False, "grid": False}
DEFAULTS: dict[str, dict] = {
    "xyplot": {**_LIMITS, **_MARKS, **_AXES},
    "histplot": {"nbins": 10, "z1": None, "z2": None, "top_closed": True, **_LIMITS,
                 "logy": True, **_AXES},
    "radplot": {"rinner": 0.0, "router": 8.0, **_LIMITS, **_MARKS, **_AXES},
    "surfplot": {"ncolumns": 21, "nlines": 21, "axes": True, "angh": -33.0, "angv": 25.0,
                 "floor": None, "ceiling": None, "banner": True},
    "cntrplot": {"ncolumns": 21, "nlines": 21, "floor": None, "ceiling": None, "zero": 0.0,
                 "ncontours": 5, "interval": 0.0, "nhi": -1, "dashpat": 528, "label": False,
                 **_AXES, "fill": False},
}
#: The colon commands that always speak of one plot; the others, of the one on the screen.
_HOME = {**dict.fromkeys(("nbins", "z1", "z2", "top_closed"), "histplot"),
         **dict.fromkeys(("rinner", "router"), "radplot"),
         **dict.fromkeys(("axes", "angh", "angv"), "surfplot"),
         **dict.fromkeys(("zero", "ncontours", "interval", "nhi", "dashpat", "label"),
                         "cntrplot")}
COMMANDS = ("photcolumns", "usercolumns", "xcolumn", "ycolumn", "hcolumn", "xposcolumn",
            "yposcolumn", "eparam", "unlearn", "x1", "x2", "y1", "y2", "marker", "szmarker",
            "grid", "logx", "logy", "box", "ticklabels", "majrx", "minrx", "majry", "minry",
            "round", "fill", "nbins", "z1", "z2", "top_closed", "rinner", "router",
            "ncolumns", "nlines", "axes", "angh", "angv", "floor", "ceiling", "zero",
            "ncontours", "interval", "nhi", "dashpat", "label", "delete")
_LEAST = {"nbins": 1, "ncolumns": 2, "nlines": 2, "szmarker": 0}

HELP = [
    ("x / h", "plot one column against another, or a histogram"),
    ("o", "the values of the star nearest the cursor"),
    ("r / s / c", "radial profile, surface or contours of the star"),
    ("m", "the pixels around the star"),
    ("l", "the columns of the catalogue"),
    ("d / u", "mark the star for deletion, or unmark it"),
    ("( / )", "mark every star to the left, or to the right"),
    ("v / ^", "mark every star below, or above"),
    ("b", "mark the stars in a box, a corner at each b"),
    ("t", "the keys above mark, or unmark"),
    ("f", "delete the marked stars"),
    ("z", "bring every star back"),
    ("p", "draw the plot again"),
    ("g / i", "use the plot's cursor, or the image's"),
    ("e", "end, and write the catalogue"),
    ("q q", "end, and write nothing"),
    (":xcolumn NAME", "and :ycolumn, :hcolumn: what is plotted"),
    (":usercolumns A,B", "read more columns"),
    (":nbins 20", "and the other parameters of the plot, by name"),
]


def match(word: str, names) -> str:
    """strdic: the name a word is, or the only one it abbreviates; '' when there is none."""
    if word in names:
        return word
    found = [n for n in names if n.startswith(word)] if word else []
    return found[0] if len(found) == 1 else ""


def settings(changes: dict[str, object] | None = None) -> dict[str, dict]:
    """The plots' parameters, with 'plot.name' changes."""
    out = {plot: dict(values) for plot, values in DEFAULTS.items()}
    for key, value in (changes or {}).items():
        plot, _, name = key.partition(".")
        plot = match(plot, PLOTS)
        if not plot or name not in out[plot]:
            advice.fail(f"{key} is not a parameter of pexamine's plots",
                        "write plot.name=value, as in histplot.nbins=20; the plots are "
                        + ", ".join(PLOTS), CatalogError)
        given = _parse(plot, name, str(value))
        if given is _BAD:
            advice.fail(f"{key} cannot be {value}", f"it is {out[plot][name]} by default",
                        CatalogError)
        out[plot][name] = given
    return out


_BAD = object()


def _parse(plot: str, name: str, text: str):
    """A value as the parameter's type has it, or _BAD."""
    default = DEFAULTS[plot][name]
    if isinstance(default, bool):
        word = match(text.strip().lower(), ("yes", "no", "true", "false"))
        return word in ("yes", "true") if word else _BAD
    if name == "marker":
        return match(text.strip(), MARKERS) or "box"
    if default is None and text.strip().upper().startswith("INDEF") or text == "None":
        return None
    value = iraffmt.ctod(text.strip())
    if value is None or value >= 1.6e38 or value < _LEAST.get(name, -math.inf):
        return _BAD
    return int(value) if isinstance(default, int) else float(value)


def _say(value) -> str:
    if value is None:
        return "INDEF"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return iraffmt.g(value) if isinstance(value, float) else str(value)


def _g(value) -> str:
    return "INDEF" if value >= INDEF else iraffmt.g(float(value))


# ------------------------------------------------------------------- the catalogue

class Catalogue:
    """The file: its columns as pexamine loads them, and what it writes back."""

    def __init__(self, path) -> None:
        self.path = Path(path)
        self.text = ptools.is_text_catalogue(path)
        self.keys: ptools.Keys | None = None
        if self.text:
            self.lines = ptools.read_lines(path)
            self.keys = ptools.Keys()
            self.count = sum(kind == "record"
                             for kind, _ in ptools.records(self.lines, self.keys))
        else:
            self.table = ptables.read(path)
            self.count = len(self.table)

    def load(self, names: list[str], most: int, first: int) -> dict[str, np.ndarray]:
        """The columns asked for that the file has, INDEF where it has no number."""
        out: dict[str, np.ndarray] = {}
        stop = max(first - 1, 0) + most
        if not self.text:
            rows = slice(max(first - 1, 0), stop)
            for name in names:
                c = self.table.find(name) or self.table.find(name + "[1]")
                if c is None:
                    continue
                shown = name if self.table.find(name) else name + "[1]"
                data = np.full(len(c.data[rows]), INDEF, f32)
                if c.kind in "ird":
                    data = np.where(c.null[rows], INDEF, c.data[rows].astype(f32)).astype(f32)
                out[shown] = data
            return out
        keys, chosen, values, number = ptools.Keys(), None, [], 0
        for kind, _ in ptools.records(self.lines, keys):
            if kind != "record":
                continue
            number += 1
            if chosen is None:
                chosen = _choose(keys, names)
                values = [[] for _ in chosen]
            if first <= number <= stop:
                for column, (_, f, element) in zip(values, chosen, strict=True):
                    column.append(_number(f.at(element)))
        return {name: np.array(column, f32)
                for (name, _, _), column in zip(chosen or [], values, strict=True)}

    def units(self, name: str) -> str:
        if self.text:
            f = self.keys.find(name.partition("[")[0])
            return f.units if f else ""
        c = self.table.find(name)
        return c.units if c else ""

    def columns(self) -> list[tuple[str, str, str]]:
        """Every column's name, type and units, an array's values one by one."""
        if not self.text:
            types = {"i": "integer", "r": "real", "d": "double", "b": "boolean"}
            return [(c.name, types.get(c.kind, "character"), c.units)
                    for c in self.table.columns]
        types = {"int": "integer", "real": "real", "bool": "boolean"}
        out = []
        for f in self.keys.fields:
            if not f.parameter:
                many = len(f.values) > 1
                out += [(f"{f.name}[{k + 1}]" if many else f.name,
                         types.get(f.type, "character"), f.units)
                        for k in range(max(len(f.values), 1))]
        return out

    def write(self, target, flags: np.ndarray, first: int, deleted: bool) -> int:
        """The stars that are deleted, or the others, those never loaded among them."""
        gone = np.zeros(self.count, bool)
        start = max(first - 1, 0)
        gone[start:start + len(flags)] = flags == DELETE
        keep = gone if deleted else ~gone
        if not self.text:
            ptables.write(target, self.table.take(np.flatnonzero(keep)))
        else:
            out, number = [], 0
            for kind, lines in ptools.records(self.lines, ptools.Keys()):
                if kind != "record":
                    out += lines
                    continue
                if keep[number]:
                    out += lines
                number += 1
            ptools.write_lines(target, out)
        return int(keep.sum())


def _choose(keys: ptools.Keys, names: list[str]) -> list[tuple[str, ptools.Field, int]]:
    """pt_fields: one value of each field, the first when an array says no other."""
    out = []
    for f, ranges in keys.expand(",".join(names)):
        element = 1
        if ranges:
            found = ptools.decode_ranges(ranges)
            element = found[0] if found else 1
        if len(f.values) == 1:
            out.append((f.name, f, 1))
        elif 1 <= element <= len(f.values):
            out.append((f"{f.name}[{element}]", f, element))
    return out


def _number(text: str) -> np.float32:
    value = iraffmt.ctod(text.strip())
    return INDEF if value is None or not abs(value) < 1.6e38 else f32(value)


def _names(text: str) -> list[str]:
    word = text.strip()
    if word in ("daophot", "DAOPHOT"):
        return list(DAOPHOT)
    if word in ("apphot", "APPHOT"):
        return list(APPHOT)
    return [w[:SZCOLNAME].upper() for w in word.replace(",", " ").split()]


# ------------------------------------------------------------------------ the plots

@dataclass
class Frame:
    """One plot, as IRAF puts it on the device."""

    kind: str
    title: list[str]
    xlabel: str = ""
    ylabel: str = ""
    window: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0)
    xtran: str = "linear"
    ytran: str = "linear"
    viewport: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0)
    box: bool = True
    square: bool = False
    marker: str = "box"
    szmarker: float = 1.0
    #: The points drawn, and in an x-y plot which of the stars each is.
    x: np.ndarray = field(default_factory=lambda: np.zeros(0, f32))
    y: np.ndarray = field(default_factory=lambda: np.zeros(0, f32))
    stars: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    #: The ones with a cross over them.
    crosses: list[int] = field(default_factory=list)
    drawing: object = None              #: a surface, or a contour map
    corner: tuple[int, int] = (1, 1)    #: the first column and line of a contour map
    again: object = None                #: the contour map on another place of the page

    def to_page(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """gctran to NDC: where world coordinates are on the page."""
        x1, x2, y1, y2 = self.window
        v1, v2, w1, w2 = self.viewport
        return (_page(x, x1, x2, self.xtran, v1, v2), _page(y, y1, y2, self.ytran, w1, w2))

    def graph(self):
        """The plot as core.graph draws it, in a file or in the window."""
        from . import graph

        logx, logy = self.xtran != "linear", self.ytran != "linear"
        g = graph.Graph(self.title, self.xlabel, self.ylabel, logy=logy, logx=logx)
        g.window, g.xtran, g.ytran = self.window, self.xtran, self.ytran
        g.frame = self.box
        g.square = self.square
        if self.kind == "surfplot":
            _surface_graph(g, self.drawing[0], self.drawing[1])
        elif self.kind == "cntrplot":
            m, (c1, l1) = self.drawing, self.corner
            for level in m.levels:
                for curve in level.curves:
                    g.line(curve[:, 0] + c1 - 1, curve[:, 1] + l1 - 1)
            for x, y, text, angle, height in m.texts:
                g.label(x + c1 - 1, y + l1 - 1, text.strip(), angle=angle, size=height)
        elif self.kind == "histplot":
            g.line(self.x, self.y)
        else:
            for x, y in zip(self.x, self.y, strict=True):
                g.mark(x, y, self.marker, self.szmarker)
            at = {int(s): k for k, s in enumerate(self.stars)}
            for star in self.crosses:
                if star in at:
                    k = at[star]
                    g.mark(self.x[k], self.y[k], "cross", CROSS, color=2)
        return g


def _surface_graph(g, s, axes: bool) -> None:
    from . import surface

    drawing = surface.draw(s, axes) if axes else s.bare
    lo, hi = surface.viewport(True)[:2]
    pad = 1023.0 / 8
    g.window, g.frame, g.lock_aspect = (1 - pad, 1024 + pad, 1 - pad, 1024 + pad), False, True
    xs, ys, seen = [], [], set()
    for line in drawing.lines:
        key = tuple(map(tuple, line))
        if key in seen:
            continue
        seen.add(key)
        pts = np.asarray(line, float) / 32767
        xs += [*(1 + (pts[:, 0] - lo) / (hi - lo) * 1023), np.nan]
        ys += [*(1 + (pts[:, 1] - lo) / (hi - lo) * 1023), np.nan]
    if xs:
        g.line(np.asarray(xs), np.asarray(ys))


def _page(values, a, b, tran: str, v1, v2) -> np.ndarray:
    def to(v):
        v = np.asarray(v, float)
        if tran == "linear":
            return v
        if tran == "log":
            return np.log10(np.where(v > 0, v, 1e-37))
        return np.where(v > 10, np.log10(np.maximum(v, 1)),
                        np.where(v >= -10, v / 10, -np.log10(np.maximum(-v, 1))))

    low, high = float(to(a)), float(to(b))
    return v1 + (to(values) - low) / ((high - low) or 1.0) * (v2 - v1)


def _axes(frame: Frame, p: dict, lines: int) -> None:
    """glabax: the window as the axes leave it, and where on the page they are, under
    `lines` lines of title."""
    logx, logy = p.get("logx", False), p["logy"]
    frame.xtran, frame.ytran = ("log" if v else "linear" for v in (logx, logy))
    x1, x2, y1, y2 = (f32(v) for v in frame.window)
    frame.box = p["box"]
    frame.square = not p["fill"]
    if p["box"]:
        x1, x2, _ = plotgraph.fp_nondegenr(x1, x2)
        y1, y2, _ = plotgraph.fp_nondegenr(y1, y2)
        if logx and (x1 <= 0 or x2 <= 0):
            frame.xtran = "elog"
        if logy and (y1 <= 0 or y2 <= 0):
            frame.ytran = "elog"
        x1, x2 = plotgraph.round_axis(x1, x2, p["majrx"], frame.xtran, p["round"])
        y1, y2 = plotgraph.round_axis(y1, y2, p["majry"], frame.ytran, p["round"])
        v = [0.1375, 0.8625, 0.147, 0.9412 - 0.0294 * (lines - 1)]
        if frame.square:
            half = min(v[1] - v[0], (v[3] - v[2]) * 0.77) / 2
            v[0], v[1] = 0.5 - half, 0.5 + half
        frame.viewport = tuple(v)
    frame.window = tuple(float(v) for v in (x1, x2, y1, y2))


def limits(values: np.ndarray) -> tuple[np.float32, np.float32]:
    """pt_alimr: the extremes of what is not INDEF, or INDEF."""
    good = values[values < INDEF]
    return (good.min(), good.max()) if good.size else (INDEF, INDEF)


def _window(p: dict, xs, ys, room: float) -> tuple:
    out = []
    for names, values in ((("x1", "x2"), xs), (("y1", "y2"), ys)):
        low, high = limits(np.asarray(values, f32))
        reach = f32(f32(room) * f32(high - low))
        a, b = p[names[0]], p[names[1]]
        out += [f32(low - reach) if a is None else f32(a),
                f32(high + reach) if b is None else f32(b)]
    return tuple(out)


def histogram(values, flags, p: dict):
    """The histogram as a line, its limits, or None when the values have no range."""
    nbins = p["nbins"]
    low, high = limits(values)
    z1 = low if p["z1"] is None else f32(p["z1"])
    z2 = high if p["z2"] is None else f32(p["z2"])
    z1, z2 = min(z1, z2), max(z1, z2)
    if plotgraph.fp_equalr(z1, z2):
        return None
    counts = np.zeros(nbins + 1, int)
    dz = f32(f32(nbins) / f32(z2 - z1))
    good = values[(flags == GOOD) & (values >= z1) & (values <= z2)]
    np.add.at(counts, np.minimum(((good - z1).astype(f32) * dz).astype(f32).astype(int),
                                 nbins), 1)
    if p["top_closed"]:
        counts[nbins - 1] += counts[nbins]
    step = f32(f32(z2 - z1) / f32(nbins))
    xs, ys = [z1], [0.0]
    for k in range(nbins):
        xs += [xs[-1], f32(xs[-1] + step)]
        ys += [float(counts[k])] * 2
    return np.array([*xs, xs[-1]], f32), np.array([*ys, 0.0], f32), z1, z2


def radial(data: np.ndarray, x, y, rin: float, rout: float):
    """pt_radpix: the pixels between two radii, their distances and values."""
    ny, nx = data.shape
    x, y, rout = f32(x), f32(y), f32(rout)
    if x + rout < 1 or x - rout > nx or y + rout < 1 or y - rout > ny:
        return np.zeros(0, f32), np.zeros(0, f32)
    c1 = int(f32(max(1.0, min(float(nx), float(f32(x - rout)))) + 0.5))
    c2 = int(f32(min(float(nx), max(1.0, float(f32(x + rout)))) + 0.5))
    l1 = int(f32(max(1.0, min(float(ny), float(f32(y - rout)))) + 0.5))
    l2 = int(f32(min(float(ny), max(1.0, float(f32(y + rout)))) + 0.5))
    jj, ii = np.mgrid[l1:l2 + 1, c1:c2 + 1].astype(f32)
    r2 = ((x - ii) ** 2 + (y - jj) ** 2).astype(f32)
    inside = (r2 > f32(rin) ** 2) & (r2 <= rout ** 2)
    return np.sqrt(r2[inside]), data[l1 - 1:l2, c1 - 1:c2][inside].astype(f32)


# ---------------------------------------------------------------------- the session

class Session:
    """The catalogue on the screen. `cursor` is the one the next key comes from, g (the
    plot) or i (the image); `ended` is '' while it goes on, then 'exit' or 'quit'."""

    def __init__(self, path, data=None, image: str = "", photcolumns: str = "daophot",
                 usercolumns: str = "", xcolumn: str = "mag", ycolumn: str = "merr",
                 hcolumn: str = "mag", xposcolumn: str = "xcenter",
                 yposcolumn: str = "ycenter", max_nstars: int = 5000, first_star: int = 1,
                 match_radius: float = 2.0, plots: dict[str, dict] | None = None,
                 use_display: bool | None = None) -> None:
        self.catalogue = Catalogue(path)
        self.data = None if data is None else np.asarray(data, f32)
        self.image = image
        self.plots = plots or settings()
        self.most, self.first, self.radius = max_nstars, first_star, match_radius
        self.use_display = data is not None if use_display is None else use_display
        self.out = ""
        self.frames: list[Frame] = []
        self.plot = "xyplot"
        self.cursor = "g"
        self.undelete = False
        self.ended = ""
        self.waiting: tuple | None = None       #: ('q',) or ('b', x, y)
        self.center: tuple | None = None        #: of the last radial plot, surface...
        #: What is on the screen when a window zooms: the frame's window, width, height.
        self.view: tuple | None = None
        self.last = (0.0, 0.0)
        #: Each cursor's lines as they came, to do it all again from two files.
        self.typed: dict[str, list[str]] = {"g": [], "i": []}
        self._star: tuple | None = None         #: where the star the key found is plotted
        self.requested = {"x": xcolumn.upper(), "y": ycolumn.upper(), "h": hcolumn.upper(),
                          "xpos": xposcolumn.upper(), "ypos": yposcolumn.upper()}
        self.stored: dict[str, str] = {}
        self.photometry, self.user = _names(photcolumns), _names(usercolumns)
        self.columns: dict[str, np.ndarray] = {}
        self.stars = 0
        self._read()
        self.flags = np.zeros(self.stars, int)
        self.loaded = self.stars
        self._draw()
        self._count()

    # ---- the data
    def _read(self) -> None:
        asked = [*self.photometry, *self.user][:MAXNCOLS]
        self.columns = self.catalogue.load(asked, self.most, self.first)
        self.stars = max((len(c) for c in self.columns.values()), default=0)
        for which, name in self.requested.items():
            self.stored[which] = match(name, list(self.columns))

    def values(self, which: str) -> np.ndarray | None:
        """The column plotted in x, y or h, or the coordinates xpos and ypos."""
        name = self.stored.get(which, "")
        return self.columns[name] if name else None

    @property
    def xy(self):
        x, y = self.values("x"), self.values("y")
        return None if x is None or y is None else (x, y)

    @property
    def positions(self):
        x, y = self.values("xpos"), self.values("ypos")
        return None if x is None or y is None else (x, y)

    def say(self, text: str) -> None:
        self.out += text + "\n"

    def _count(self) -> None:
        if self.xy is not None:
            self.say(f"nstars read: {self.stars}  first_star: {self.first}  "
                     f"max_nstars: {self.most}")

    def _label(self, which: str) -> str:
        name = self.stored[which]
        units = self.catalogue.units(name) if name else ""
        return f"{name or 'UNDEFINED'} {'' if self.catalogue.text else 'in '}{units}"

    # ---- plots
    def _draw(self) -> None:
        plot = getattr(self, "_" + self.plot)()
        if plot is not None:
            self.frames.append(plot)
            self.view = None

    def _xyplot(self) -> Frame | None:
        if self.xy is None:
            self.say(f"Cannot plot X: {self._label('x')} versus Y: {self._label('y')}")
            return None
        p, (x, y) = self.plots["xyplot"], self.xy
        frame = Frame("xyplot", [self.catalogue.path.name], self._label("x"),
                      self._label("y"), _window(p, x, y, 0.05), marker=p["marker"],
                      szmarker=p["szmarker"])
        _axes(frame, p, 1 + p["banner"])
        shown = np.flatnonzero((self.flags != DELETE) & (x < INDEF) & (y < INDEF))
        frame.x, frame.y, frame.stars = x[shown], y[shown], shown
        frame.crosses = [int(k) for k in np.flatnonzero(self.flags == MARK)]
        return frame

    def _histplot(self) -> Frame | None:
        h, p = self.values("h"), self.plots["histplot"]
        if h is None:
            self.say(f"Cannot plot histogram of {self._label('h')}")
            return None
        got = histogram(h, self.flags, p)
        if got is None:
            self.say("Warning: Histogram has no data range.")
            return None
        xs, ys, z1, z2 = got
        frame = Frame("histplot", [f"Histogram from z1={_g(z1)} to z2={_g(z2)}, "
                                   f"nbins={p['nbins']}", self.catalogue.path.name],
                      self._label("h"), f"N({self.stored['h']})", _window(p, xs, ys, 0.0),
                      x=xs, y=ys)
        _axes(frame, p, 2 + p["banner"])
        return frame

    def _pixels(self, what: str) -> bool:
        if self.data is None:
            self.say("The input image is undefined")
        elif self.center is None or max(self.center) >= INDEF:
            self.say(f"The {what} is undefined")
        else:
            return True
        return False

    def _radplot(self) -> Frame | None:
        if not self._pixels("radial profile plot center"):
            return None
        p, (x, y) = self.plots["radplot"], self.center
        rin, rout = p["rinner"], p["router"]
        if rout <= rin:
            self.say(f"The outer radius {_g(rout)} is <= the inner radius {_g(rin)}")
            return None
        rs, zs = radial(self.data, x, y, rin, rout)
        if not rs.size:
            self.say(f"The object at {_g(x)} {_g(y)} is off the image")
            return None
        frame = Frame("radplot", [f"{self.image}: xc={_g(x)}  yc={_g(y)}  "
                                  f"rinner={_g(rin)}  router={_g(rout)}",
                                  "Radial Profile Plot"], "Radial distance (pixels)",
                      "Intensity (counts)", _window(p, rs, zs, 0.0), marker=p["marker"],
                      szmarker=p["szmarker"], x=rs, y=zs)
        _axes(frame, p, 2 + p["banner"])
        return frame

    def _section(self, p: dict):
        from .examine import _box_limits, _gdata

        got = _gdata(self.data, *_box_limits(*self.center, p["ncolumns"], p["nlines"]))
        if got is None or min(got[4].shape) < 2:
            self.say("The requested image section is off the image")
            return None
        if not np.isfinite(got[4]).all():
            self.say("There are blank (NaN) pixels around the star")
            return None
        return got

    def _where(self, what: str, box) -> list[str]:
        x, y = self.center
        return [f"Object at x: {_g(x)}  y: {_g(y)}",
                f"{what} plot of {self.image}[{box[0]}:{box[1]},{box[2]}:{box[3]}]"]

    def _surfplot(self) -> Frame | None:
        from . import ncar, surface

        p = self.plots["surfplot"]
        got = self._section(p) if self._pixels("surface plot center") else None
        if got is None:
            return None
        low, high = p["floor"], p["ceiling"]
        if low is not None and high is not None:
            low, high = min(low, high), max(low, high)
        z = got[4].astype(f32)
        z = z if low is None else np.maximum(z, f32(low))
        z = z if high is None else np.minimum(z, f32(high))
        try:
            s = surface.surface(z, self.image, "", angh=p["angh"], angv=p["angv"], xres=0,
                                yres=0)
        except surface.SurfaceError as error:
            self.say(str(error))
            return None
        s.ends = tuple(got[:4])
        s.bare = None if p["axes"] else ncar.srfgk(
            s.m1, s.m2, s.x, s.y, s.eye, surface.viewport(True), frame=s.to_frame.limits)[0]
        return Frame("surfplot", self._where("Surface", got), box=False,
                     drawing=(s, p["axes"]), viewport=surface.viewport(True))

    def _cntrplot(self) -> Frame | None:
        from . import contour

        p = dict(self.plots["cntrplot"])
        got = self._section(p) if self._pixels("center of the contour plot") else None
        if got is None:
            return None
        x1, x2, y1, y2, z = got
        zero = f32(p["zero"]) if abs(p["zero"]) > 1.192e-7 else f32(0)
        z = (z.astype(f32) - zero).astype(f32)
        ends = [f32(f32(extreme if value is None else value) - (0 if value is None else zero))
                for value, extreme in ((p["floor"], z.min()), (p["ceiling"], z.max()))]
        low, high = (f32(1.192e-7) if v == 0 else v for v in ends)

        def trace(viewport=None):
            return contour.contour(z, self.image, "", floor=low, ceiling=high,
                                   ncontours=max(p["ncontours"], 0), interval=p["interval"],
                                   nhi=p["nhi"], dashpat=p["dashpat"], label=p["label"],
                                   xres=0, yres=0, fill=p["fill"], viewport=viewport)

        try:
            m = trace()
        except contour.ContourError as error:
            self.say(str(error))
            return None
        frame = Frame("cntrplot", self._where("Contour", got), "", "",
                      (float(x1), float(x2), float(y1), float(y2)), box=p["box"],
                      drawing=m, corner=(x1, y1), viewport=m.drawing.viewport)
        frame.again = trace
        frame.title.append(m.caption[:1].upper() + m.caption[1:])
        return frame

    # ---- finding stars
    def nearest(self, x: float, y: float, on_image: bool, allowed=None) -> int | None:
        """pt_fstarg: the star nearest on the page, or within match_radius of the image's
        cursor."""
        pair = self.positions if on_image else self.xy
        xs, ys = pair
        usable = (xs < INDEF) & (ys < INDEF)
        if allowed is not None:
            usable &= allowed
        elif not on_image:
            usable &= self.flags != DELETE
        if not usable.any():
            return None
        if on_image:
            px, py, x0, y0 = xs.astype(float), ys.astype(float), x, y
        else:
            page = self._page_of
            px, py = page(xs, ys)
            x0, y0 = page(x, y)
        r2 = np.where(usable, (px - x0) ** 2 + (py - y0) ** 2, np.inf)
        star = int(np.argmin(r2))
        if on_image and r2[star] > self.radius ** 2:
            return None
        if self.view is not None and not on_image:
            self._star = float(xs[star]), float(ys[star])
        return star

    def _page_of(self, x, y):
        frame = self.frames[-1]
        if self.view is None:
            return frame.to_page(x, y)
        window, width, height = self.view
        x1, x2, y1, y2 = window
        return (_page(x, x1, x2, frame.xtran, 0, width),
                _page(y, y1, y2, frame.ytran, 0, height))

    def _point(self, x, y, on_image: bool, plots: str) -> int | None:
        """The star r, s, c and m are asked about, or None with a reason said."""
        if self.data is None:
            self.say("The input image is undefined")
        elif self.positions is None:
            self.say("The x or y coordinate data is undefined")
        elif on_image:
            return self._found(self.nearest(x, y, True))
        elif self.xy is None:
            self.say("The x or y column data is undefined")
        elif self.plot != "xyplot":
            self.say(f"Points must be marked on {plots} X-Y plot")
        else:
            return self._found(self.nearest(x, y, False))
        return None

    def _found(self, star):
        if star is None:
            self.say("Cannot find selected star in the catalog")
        return star

    # ---- keys
    def feed(self, key: str, x: float | None = None, y: float | None = None,
             text: str = "", cursor: str = "") -> None:
        """One key, at a position of the cursor it came from; for ':', its text."""
        cursor = cursor or self.cursor
        if cursor != self.cursor:
            self.typed[self.cursor].append(f"0 0 1 {cursor}")
            self.cursor = cursor
        at, self._star = (x, y), None
        self._feed(key, x, y, text, cursor)
        # a star is written where it is: the plot may have been zoomed when it was found
        at = self._star or tuple(0.0 if v is None else v for v in at)
        self.typed[cursor].append(f"{at[0]:.7g} {at[1]:.7g} 1 {key}"
                                  + (f" {text}" if text and key != ":" else text))

    def _feed(self, key, x, y, text, cursor) -> None:
        x, y = self.last[0] if x is None else x, self.last[1] if y is None else y
        if key == ":":
            words = text.split(None, 3)
            if words and words[0][0].isdigit():
                numbers = []
                while words and len(numbers) < 2 and iraffmt.ctod(words[0]) is not None \
                        and words[0][0] in "0123456789.+-":
                    numbers.append(iraffmt.ctod(words.pop(0)))
                x, y = numbers[0], numbers[-1]
                rest = " ".join(words)
                key, text = rest[:1], rest[1:].strip()
        self.last = (x, y)
        waiting, self.waiting = self.waiting, None
        if waiting and waiting[0] == "q":
            self.ended = "quit" if key == "q" else ""
            return
        if waiting and waiting[0] == "b":
            self._mark_box(waiting[1], waiting[2], x, y, cursor == "i")
            return
        self._key(key, x, y, text, cursor == "i")

    def _key(self, key, x, y, text, on_image) -> None:
        if key == "q":
            self.waiting = ("q",)
            self.say("Type 'q' to confirm quit without saving edits")
        elif key == "e":
            self.ended = "exit"
        elif key == "?":
            width = max(len(k) for k, _ in HELP)
            self.out += "".join(f"{k:<{width}}  {what}\n" for k, what in HELP)
        elif key == "g":
            self.cursor = "g"
        elif key == "i":
            if self.use_display:
                self.cursor = "i"
            else:
                self.say("The image display is not available")
        elif key in ("x", "h"):
            plot = "xyplot" if key == "x" else "histplot"
            if self.plot != plot:
                self.plot = plot
                self._draw()
        elif key == "p":
            self._draw()
        elif key == "l":
            self._list()
        elif key == "o":
            self._object(x, y, on_image)
        elif key == "m":
            star = self._point(x, y, on_image, "an")
            if star is not None:
                self._print(*(c[star] for c in self.positions))
        elif key in ("r", "s", "c"):
            star = self._point(x, y, on_image, "the")
            if star is not None:
                plot = {"r": "radplot", "s": "surfplot", "c": "cntrplot"}[key]
                center = tuple(c[star] for c in self.positions)
                if plot != self.plot or center != self.center:
                    self.plot, self.center = plot, center
                    self._draw()
        elif key == "z":
            self.flags[:] = GOOD
            self._draw()
        elif key == "f":
            self.flags[self.flags == MARK] = DELETE
            self._draw()
        elif key in ("d", "u"):
            self._one(key == "u", x, y, on_image)
        elif key == "t":
            self.undelete = not self.undelete
            self.say(f"Now {'un' if self.undelete else ''}deleting points")
        elif key in ("(", ")", "^", "v"):
            self._side(key, x, y, on_image)
        elif key == "b":
            if self._can_mark(on_image):
                self.waiting = ("b", x, y)
                self.say("again:")
        elif key == ":":
            self.colon(text)
        else:
            self.say("Unknown or ambiguous keystroke command\a")

    # ---- marking
    def _can_mark(self, on_image: bool, hist: bool = False) -> bool:
        if on_image:
            if self.positions is None:
                self.say("The x or y coordinate data is undefined")
            return self.positions is not None
        if self.plot == "xyplot" and self.xy is not None:
            return True
        if hist and self.plot == "histplot" and self.values("h") is not None:
            return True
        self.say("Invalid plot type for (un)deleting points")
        return False

    def _one(self, undelete: bool, x, y, on_image: bool) -> None:
        if on_image and self.positions is None:
            self.say("The x or y coordinate data is undefined")
            return
        if not on_image and (self.xy is None or self.plot != "xyplot"):
            self.say(f"Invalid plot type for {'un' if undelete else ''}deleting points")
            return
        star = self.nearest(x, y, on_image, self.flags == (MARK if undelete else GOOD))
        if star is not None:
            self.flags[star] = GOOD if undelete else MARK
            self._crosses()

    def _side(self, key: str, x, y, on_image: bool) -> None:
        across = key in "()"
        if not self._can_mark(on_image, hist=across):
            return
        if on_image:
            values = self.positions[0 if across else 1]
        elif self.plot == "histplot":
            values = self.values("h")
        else:
            values = self.xy[0 if across else 1]
        at = f32(x if across else y)
        self._mark(values < at if key in "(v" else values > at, on_image)

    def _mark_box(self, x1, y1, x2, y2, on_image: bool) -> None:
        xs, ys = self.positions if on_image else self.xy
        self._mark((xs >= f32(min(x1, x2))) & (xs <= f32(max(x1, x2)))
                   & (ys >= f32(min(y1, y2))) & (ys <= f32(max(y1, y2))), on_image)

    def _mark(self, which: np.ndarray, on_image: bool) -> None:
        before, after = (MARK, GOOD) if self.undelete else (GOOD, MARK)
        self.flags[which & (self.flags == before)] = after
        if self.plot == "xyplot" and self.xy is not None:
            self._crosses()
        elif self.plot in ("xyplot", "histplot"):
            self._draw()
        elif on_image:
            self.say("Replot x-y or histogram to show (un)deletions")

    def _crosses(self) -> None:
        if self.plot == "xyplot" and self.frames and self.frames[-1].kind == "xyplot":
            self.frames[-1].crosses = [int(k) for k in np.flatnonzero(self.flags == MARK)]

    # ---- listings
    def _list(self) -> None:
        self.out += f"\n{'COLUMN':<79}  {'TYPE':<9}  UNITS\n\n"
        for name, kind, units in self.catalogue.columns():
            self.out += f"{name:<79}  {kind:<9}  {units}\n"
        self.out += "\n"

    def _object(self, x, y, on_image: bool) -> None:
        if on_image and self.positions is None:
            self.say("The x or y coordinate data is undefined")
            return
        if not on_image and self.xy is None:
            self.say("The x or y column data is undefined")
            return
        if not on_image and self.plot != "xyplot":
            self.say("Points must be marked on an x-y plot")
            return
        star = self.nearest(x, y, on_image)
        if star is None:
            self.say("Star not found")
            return
        self.out += f"\n{'COLUMN':<19}  VALUE  (UNITS)\n\n"
        for name, column in self.columns.items():
            self.out += f"{name:<19}  {_g(column[star])}  ({self.catalogue.units(name)})\n"
        self.out += "\n"
        self.say("Star found")
        self.found = star
        if on_image and self.plot == "xyplot" and self.xy is not None:
            self.cursor = "g"

    def _print(self, x, y) -> None:
        from .examine import _box_limits, _gdata

        got = _gdata(self.data, *_box_limits(x, y, 11, 11))
        if got is None:
            self.say("The requested image section is off the image")
            return
        x1, x2, y1, y2, box = got
        self.out += "\n    " + "".join(f" {i:4d} " for i in range(x1, x2 + 1)) + "\n"
        for j in range(y2, y1 - 1, -1):
            self.out += f"{j:4d}" + "".join(
                f" {iraffmt.printf(float(v), 'g', None, 5).strip():>5}"
                for v in box[j - y1]) + "\n"
        self.out += "\n"

    # ---- colon commands
    def colon(self, text: str) -> None:
        word, _, rest = text.strip().partition(" ")
        rest = rest.strip()
        if not word:
            return
        name = match(word, COMMANDS)
        if not name:
            self.say("Unknown or ambiguous colon command\a")
        elif name in ("photcolumns", "usercolumns"):
            self._column_lists(name, rest)
        elif name.endswith("column"):
            self._column(name[:-len("column")], rest)
        elif name in ("eparam", "unlearn"):
            self._pset(name, rest)
        elif name == "delete":
            word = match(rest.lower(), ("yes", "no"))
            if word:
                self.undelete = word == "no"
            else:
                self.say(f"delete = {_say(not self.undelete)}")
        else:
            self._parameter(name, rest)

    def _parameter(self, name: str, text: str) -> None:
        plot = _HOME.get(name, self.plot)
        if name not in self.plots[plot]:
            self.say(f"{plot} has no {name}")
            return
        value = _parse(plot, name, text.split()[0]) if text else _BAD
        if value is _BAD:
            self.say(f"{name} = {_say(self.plots[plot][name])}")
        else:
            self.plots[plot][name] = value

    def _pset(self, name: str, text: str) -> None:
        plot = match(text.split()[0], PLOTS) if text else ""
        if not text:
            self.say("The parameter set is undefined")
        elif not plot:
            self.say(f"The parameter set {text.split()[0]} is undefined")
        elif name == "unlearn":
            self.plots[plot] = dict(DEFAULTS[plot])
            self._draw()
        else:
            self.out += "".join(f"{plot}.{k} = {_say(v)}\n"
                                for k, v in self.plots[plot].items())

    _WHICH = {"x": "X column", "y": "Y column", "h": "Histogram column",
              "xpos": "X coord column", "ypos": "Y coord column"}
    _RESET = {"x": ("xyplot", ("x1", "x2")), "y": ("xyplot", ("y1", "y2")),
              "h": ("histplot", ("z1", "z2", "x1", "x2", "y1", "y2"))}

    def _column(self, which: str, text: str) -> None:
        if not text:
            self.say(f"{self._WHICH[which]} requested: {self.requested[which]}  "
                     f"stored: {self.stored[which]}")
            return
        name = self.requested[which] = text.split()[0].upper()[:SZCOLNAME]
        found = match(name, list(self.columns))
        if not found:
            self.say(f"Column {name} not found")
            return
        self.stored[which] = found
        if which in self._RESET:
            plot, names = self._RESET[which]
            self.plots[plot].update(dict.fromkeys(names))
            self._draw()

    def _column_lists(self, name: str, text: str) -> None:
        mine = "photometry" if name == "photcolumns" else "user"
        if text:
            setattr(self, mine, _names(text.split()[0]))
            self._read()
            self._draw()
            self._count()
            return
        # how many of the columns read are photometry's
        ours = {n.partition("[")[0] for n in self.photometry}
        phot = [n for n in self.columns if n.partition("[")[0] in ours]
        stored = phot if mine == "photometry" else [n for n in self.columns if n not in phot]
        asked = getattr(self, mine)
        title = "PHOTOMETRY COLUMNS" if mine == "photometry" else "USER COLUMNS"
        self.out += f"\n{title}\n\n"
        for k in range(max(len(asked), len(stored))):
            left = asked[k] if k < len(asked) else ""
            right = stored[k] if k < len(stored) else ""
            self.out += f"    requested: {left:<19}    stored: {right:<19}\n"


# ---------------------------------------------------------------------- the cursors

def read_cursor(path) -> list[tuple[float | None, float | None, str, str]]:
    """The lines of a cursor file, 'x y wcs key [text]', or the key and its text alone:
    (x, y, key, text)."""
    from . import imedit

    return [(e.x, e.y, e.key, e.text) for e in imedit.read_cursor(path, " ")]


def drive(session: Session, graphics: list, image: list) -> None:
    """Each cursor's lines in turn, as the session asks for one cursor or the other."""
    left = {"g": iter(graphics), "i": iter(image)}
    while not session.ended:
        event = next(left[session.cursor], None)
        if event is None:
            return
        x, y, key, text = event
        session.feed(key, x, y, text)
