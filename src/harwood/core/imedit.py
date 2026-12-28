"""IRAF's imedit: the pixels of an image changed by hand, a region at a time.

A Session holds one image being edited and answers IRAF's keys and colon commands; the
window and a cursor file drive the same one. Ported from pkg/images/tv/imedit (t_imedit.x,
epmask.x, epsearch.x, epbackground.x, epgsfit.x, epcol.x, epline.x, epconstant.x, epmove.x,
epnoise.x, epreplace.gx, epstatistics.x, epgcur.x, epcolon.x) and checked against IRAF 2.18's
own images, printed lines and log. The arithmetic is in single precision, as IRAF's, and the
random numbers are its urand's from seed 1.

Different on purpose, where IRAF's code goes wrong:

* `=`, `<` and `>` work with maxvalue INDEF: IRAF then sets the lower limit to the largest
  real, so nothing ever matches. And in 32-bit images they compare the whole value: IRAF
  keeps its lowest 18 bits.
* Only the pixels of the region are written: IRAF writes back the box around it from single
  precision, which rounds its neighbours in a double or a 32-bit image.
* With too few background pixels a region is left alone: IRAF still adds the noise.
* A region on the last column or line can be interpolated: IRAF says it is out of bounds.
* m and n near an edge copy the part that fits on both sides, where IRAF refuses, or takes
  the pixels from the wrong place when both boxes happen to have as many.
* What is read after a change is the changed image: IRAF's statistics, and its m and n, may
  still see the pixels from before the last one.
* A mask in a .pl file keeps the regions beside the one edited: IRAF loses part of them.
* The log also has what t, +, -, =, < and > did, without which it does not repeat the edits.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; see LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, fields

import numpy as np

from . import advice, artdata, gsurfit, iraffmt
from .gtools import strdic

f32 = np.float32
RECTANGLE, CIRCULAR, SQUARE, CDIAG, LDIAG = range(5)
APERTURES = ("circular", "square")
MAX_REAL = f32(3.4028235e38)

COLONS = ("angh", "angv", "aperture", "autodisplay", "autosurface", "buffer", "command",
          "display", "eparam", "graphics", "input", "output", "radius", "search", "sigma",
          "value", "minvalue", "maxvalue", "width", "write", "xorder", "yorder")
#: The colon commands IRAF writes in its log.
LOGGED = {"aperture", "buffer", "radius", "search", "sigma", "value", "minvalue", "maxvalue",
          "width", "xorder", "yorder"}
#: Keys that take two positions. The second key is the one obeyed, as in IRAF.
TWICE = "acdlfjvE"
MOVES = "mn"

HELP = [
    ("a", "replace a rectangle by its background (two corners)"),
    ("b", "replace the aperture by its background"),
    ("c", "interpolate a rectangle across columns (two corners)"),
    ("l", "interpolate a rectangle across lines (two corners)"),
    ("f", "interpolate across a line drawn between two points"),
    ("d", "set a rectangle to value (two corners)"),
    ("e", "set the aperture to value"),
    ("v", "set a line between two points to value"),
    ("=", "set every pixel equal to this one to value"),
    ("<", "set every pixel as low as this one, or lower, to value"),
    (">", "set every pixel as high as this one, or higher, to value"),
    ("m", "copy the aperture here to a second position, in place of what is there"),
    ("n", "copy the aperture here to a second position, added to what is there"),
    ("j", "put the input's pixels back in a rectangle (two corners)"),
    ("k", "put the input's pixels back in the aperture"),
    ("u", "undo the last change; again, redo it"),
    ("i", "start over from the input"),
    ("space", "statistics of the aperture and its background"),
    ("p", "statistics and the pixels, printed"),
    ("s", "surface plot around the cursor"),
    ("g", "surface plot of the last change, before and after"),
    ("t", "search for a minimum instead of a maximum, and back"),
    ("+  -", "a radius one pixel larger, smaller"),
    (":", "a parameter: :radius 3, :value 1, :search 0, :sigma 5 ..."),
    ("E", "zoom into a rectangle (two corners)"),
    ("P", "zoom out by two"),
    ("0", "the whole image"),
    ("q", "end and save"),
    ("Q", "end without saving"),
]


@dataclass
class Settings:
    """imedit's parameters that the cursor can change."""

    aperture: str = "circular"
    radius: float = 2.0
    search: float = 2.0
    minvalue: float | None = None
    maxvalue: float | None = None
    buffer: float = 1.0
    width: float = 2.0
    xorder: int = 2
    yorder: int = 2
    value: float = 0.0
    sigma: float | None = None
    angh: float = -33.0
    angv: float = 25.0
    autodisplay: bool = True
    autosurface: bool = False


@dataclass
class Event:
    """One line of a cursor file: a position (None is INDEF), a key and its text."""

    x: float | None
    y: float | None
    key: str
    text: str = ""


@dataclass
class Box:
    """A subraster, x1..x2 by y1..y2 with both ends included, 1-based."""

    x1: int
    x2: int
    y1: int
    y2: int

    @property
    def at(self) -> tuple[slice, slice]:
        return slice(self.y1 - 1, self.y2), slice(self.x1 - 1, self.x2)

    @property
    def nx(self) -> int:
        return self.x2 - self.x1 + 1

    @property
    def ny(self) -> int:
        return self.y2 - self.y1 + 1


def _nint(value) -> int:
    value = float(value)
    return int(math.floor(value + 0.5)) if value >= 0 else -int(math.floor(0.5 - value))


def _g(value) -> str:
    return "INDEF" if value is None else iraffmt.g(float(f32(value)))


def _half(total: int) -> int:
    """SPP's integer division by two, toward zero."""
    return int(total / 2)


# -------------------------------------------------------------- cursor files

def read_cursor(path, default: str = "b") -> list[Event]:
    """clgcur's 'x y wcs key [text]' lines. The position may be left out (a key and its
    text alone, as the log has them), and so may the key, for a list of positions."""
    from pathlib import Path

    events = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if text[0] not in "+-.0123456789":
            events.append(Event(None, None, *_key(text)))
            continue
        words = text.split(None, 3)
        try:
            x, y = (None if w.upper() == "INDEF" else float(w) for w in words[:2])
            if len(words) > 2 and not words[2].startswith("#"):
                int(words[2])
        except ValueError:
            advice.fail(f"{path}:{number}: '{text}' is not 'x y wcs key'",
                        "write a position, 1 and a key on each line, as in '612 540 1 b', "
                        "or a position alone for the default key")
        if len(words) < 4 or words[2].startswith("#") or words[3].startswith("# "):
            events.append(Event(x, y, default))
        else:
            events.append(Event(x, y, *_key(words[3])))
    return events


def _key(text: str) -> tuple[str, str]:
    for octal in ("\\040", "\\40"):
        if text.startswith(octal):
            return " ", ""
    return text[0], text[1:].strip()


def read_regions(path) -> list[Event]:
    """fixpix's regions, 'x1 x2 y1 y2' or 'x y' (epgcur.x): interpolation across the
    narrower side, the columns of a square."""
    from pathlib import Path

    events = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        words = line.split("#")[0].split()
        if not words:
            continue
        numbers = []
        for word in words[:4]:
            try:
                numbers.append(float(word))
            except ValueError:
                break
        if len(numbers) not in (2, 4):
            advice.fail(f"{path}:{number}: '{line.strip()}' is not a region",
                        "write 'x1 x2 y1 y2', or 'x y' for one pixel")
        a, b, c, d = numbers if len(numbers) == 4 else (numbers[0],) * 2 + (numbers[1],) * 2
        x1, x2 = _nint(min(a, b)), _nint(max(a, b))
        y1, y2 = _nint(min(c, d)), _nint(max(c, d))
        key = "c" if x2 - x1 <= y2 - y1 else "l"
        events += [Event(x1, y1, key), Event(x2, y2, key)]
    return events


# ------------------------------------------------------------------ session

@dataclass
class Session:
    """The image being edited. `data` is a plane in the file's own pixel type, changed in
    place; `store` turns single precision values into that type."""

    data: np.ndarray
    image: str = ""
    output: str = ""
    settings: Settings = field(default_factory=Settings)
    store: Callable = None
    #: ':output name' and ':write name': whether a name is taken, and the writing.
    exists: Callable = lambda name: False
    write: Callable | None = None
    said: list[str] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    #: the parameters at the start and then every key as it was given: a cursor file that
    #: repeats the session. The log has where the search moved each region to, as IRAF's,
    #: and what is replaced near the end of a region depends on where it was moved from.
    typed: list[str] = field(default_factory=list)

    changes: int = 0
    done: bool = False
    save: bool = True
    #: ':input name': the image to go on with
    next_image: str = ""
    #: the last surface plot asked for: the pixels before, and after or None
    surface: tuple | None = None
    redraw: bool = False
    #: the box ':E' marked, for the window to zoom into
    zoom: tuple | None = None

    def __post_init__(self) -> None:
        # epnoise.x's seed and epgauss' memory live as long as the task
        self._seed, _ = artdata.new_state(1)
        self._spare: f32 | None = None
        self._xa = self._ya = self._xb = self._yb = 0
        self.begin(self.data, self.image, self.output)
        self.log += [f":aperture {self.settings.aperture}"]
        self.log += [f":{name} {self._shown(name)}" for name in
                     ("search", "radius", "buffer", "width", "value", "sigma", "xorder",
                      "yorder")]
        self.log += [f":{name} {self._shown(name)}" for name in ("minvalue", "maxvalue")
                     if getattr(self.settings, name) is not None]
        self.log.append(f"# Input image {self.image}")
        self.typed = [f":{f.name} {self._shown(f.name)}" for f in fields(Settings)]

    def begin(self, data: np.ndarray, image: str, output: str) -> None:
        """Another image, with the parameters and the random numbers as they are."""
        self.data, self.image, self.output = data, image, output
        self.original = data.copy()
        self._restart()
        if self.log:
            self.log.append(f"# Input image {image}")
        self.done, self.save, self.next_image = False, True, ""

    def _restart(self) -> None:
        self.changes = 0
        self._box: Box | None = None
        self._before = self._after = None       # the subrasters of the last change
        self._first: tuple | None = None        # a key waiting for its second position

    @property
    def waiting(self) -> str:
        """The key that waits for a second position, or nothing."""
        return self._first[0] if self._first else ""

    # ---------------------------------------------------------- the keys

    def feed(self, event: Event) -> None:
        if event.key == ":":
            self.colon(event.text)
        else:
            self.key(event.key, event.x, event.y)

    def key(self, key: str, x: float | None = None, y: float | None = None) -> None:
        """ep_gcur and the switch of t_imedit."""
        at = "" if x is None or y is None else f"{x:.10g} {y:.10g} 1 "
        self.typed.append(at + ("\\040" if key == " " else key))
        if self._first is not None:
            first, x1, y1 = self._first
            self._first = None
            if first in MOVES:
                self._second_of_move(key, x, y)
                return
            self._corners(x1, y1, x, y)
            ap = RECTANGLE
            if key in "fv":
                steep = abs(self._xb - self._xa) <= abs(self._yb - self._ya)
                ap = CDIAG if steep else LDIAG
            self._obey(key, ap)
            return
        if key in TWICE:
            self._first = (key, x, y)
            return
        if key in "bekmnps ":
            self._around(x, y)
            if key in MOVES:
                self._source = (self._xa, self._ya, self._xb, self._yb)
                self._first = (key, x, y)
                return
            self._obey(key, APERTURES.index(self.settings.aperture) + 1)
            return
        if x is not None:
            self._xa = _nint(f32(x))
        if y is not None:
            self._ya = _nint(f32(y))
        self._obey(key, RECTANGLE)

    def _corners(self, x1, y1, x2, y2) -> None:
        for name, value in (("_xa", x1), ("_ya", y1), ("_xb", x2), ("_yb", y2)):
            if value is not None:
                setattr(self, name, _nint(f32(value)))

    def _around(self, x, y) -> None:
        radius = f32(self.settings.radius)
        if x is not None:
            self._xa, self._xb = _nint(f32(x) - radius), _nint(f32(x) + radius)
        if y is not None:
            self._ya, self._yb = _nint(f32(y) - radius), _nint(f32(y) + radius)

    def _second_of_move(self, key: str, x, y) -> None:
        if key not in MOVES:
            self.said.append("The copy was given up: m and n take the same key again at the "
                             "second position")
            return
        self._around(x, y)
        self._change(key, self._move(APERTURES.index(self.settings.aperture) + 1, key))

    def _obey(self, key: str, ap: int) -> None:
        if key in "ab":
            self._change(key, self._background(ap))
        elif key == "c" or key == "f" and ap == CDIAG:
            self._change(key, self._interpolate(ap, columns=True))
        elif key in "lf":
            self._change(key, self._interpolate(ap, columns=False))
        elif key in "dev":
            self._change(key, self._constant(ap))
        elif key in "jk":
            self._change(key, self._input(ap))
        elif key in "=<>":
            self._change(key, self._replace(key))
        elif key in " p":
            self._statistics(ap, key == "p")
        elif key == "s":
            self._look()
        elif key == "g":
            self._show_surface()
        elif key == "u":
            self._undo()
        elif key == "i":
            self.data[...] = self.original
            self._restart()
            self.redraw = True
            self.log.append(f"# Input image {self.image}")
        elif key == "t":
            self._set("search", -self.settings.search)
            self.said.append(f"search {_g(self.settings.search)}")
        elif key in "+-":
            step = 1.0 if key == "+" else -1.0
            self._set("radius", max(0.0, self.settings.radius + step))
            self.said.append(f"radius {_g(self.settings.radius)}")
        elif key in "qQI":
            self.done, self.save = True, key == "q"
        elif key == "E":
            self.zoom = (self._xa, self._ya, self._xb, self._yb)
        elif key == "?":
            self.said += [f"{name}\t{what}" for name, what in HELP]
        elif key not in "rRPZ0123456789":
            self.said.append(f"{key} is not one of imedit's keys; ? lists them")

    def _change(self, key: str, box: Box | None) -> None:
        """What the switch does after a key that changes the image: the plot, the log."""
        if box is None:
            return
        self.changes += 1
        self.redraw = True
        if self.settings.autosurface:
            self._show_surface()
        ends = (self._xa, self._ya), (self._xb, self._yb)
        middle = _half(self._xa + self._xb), _half(self._ya + self._yb)
        if key in "acdfjlv":
            points = ends
        elif key in "mn":
            xa, ya, xb, yb = self._source
            points = (_half(xa + xb), _half(ya + yb)), middle
        elif key in "=<>":
            points = ends[:1]
        else:
            points = (middle,)
        self.log += [f"{x} {y} 1 {key}" for x, y in points]

    # ---------------------------------------------------------- subrasters

    def _raster(self, x1, x2, y1, y2) -> Box | None:
        """ep_gdata's limits. IRAF also refuses a box that begins on the last column or
        line; harwood does only when the region itself is not in the image."""
        nl, nc = self.data.shape
        outside = (min(self._xa, self._xb) > nc or min(self._ya, self._yb) > nl)
        if x2 < 1 or y2 < 1 or x1 > nc or y1 > nl or outside and (x1 >= nc or y1 >= nl):
            self.said.append("Pixel out of bounds")
            return None
        return Box(max(1, x1), min(nc, x2), max(1, y1), min(nl, y2))

    def _margin(self, x: int, y: int) -> Box | None:
        return self._raster(min(self._xa, self._xb) - x, max(self._xa, self._xb) + x,
                            min(self._ya, self._yb) - y, max(self._ya, self._yb) + y)

    def _read(self, box: Box) -> np.ndarray:
        return self.data[box.at].astype(f32)

    def _put(self, box: Box, values: np.ndarray, where: np.ndarray) -> Box | None:
        """The pixels of the region, and only them, into the image."""
        if not where.any():
            return None
        self._box = box
        self._before = self.data[box.at].copy()
        self._after = self._before.copy()
        self._after[where] = self.store(values[where])
        self.data[box.at] = self._after
        return box

    def _undo(self) -> None:
        if self._after is None:
            self.said.append("Can't undo last change")
            return
        self._before, self._after = self._after, self._before
        self.data[self._box.at] = self._after
        self.redraw = True
        self.changes += 1
        self.log.append("u")

    # ---------------------------------------------------------- the region

    def _search(self, data: np.ndarray, box: Box, ap: int) -> None:
        """ep_search: the region moved onto the highest pixel near its centre, or the
        lowest for a negative radius."""
        search = f32(self.settings.search)
        if search == 0:
            return
        ny, nx = data.shape
        reach = abs(search)
        xa, xb = self._xa - box.x1 + 1, self._xb - box.x1 + 1
        ya, yb = self._ya - box.y1 + 1, self._yb - box.y1 + 1
        xc, yc = f32((xa + xb) / 2), f32((ya + yb) / 2)
        i1, i2 = int(max(f32(1), xc - reach)), int(min(f32(nx), xc + reach))
        j1, j2 = int(max(f32(1), yc - reach)), int(min(f32(ny), yc + reach))
        imax, jmax = _nint(xc), _nint(yc)
        sign = 1 if search > 0 else -1
        start = (jmax - 1) * nx + imax - 1      # as the array is addressed there
        best = sign * data.ravel()[start] if 0 <= start < data.size else -np.inf
        if i2 >= i1 and j2 >= j1:
            near = sign * data[j1 - 1:j2, i1 - 1:i2].astype(float)
            if ap == CIRCULAR:
                j, i = np.ogrid[j1:j2 + 1, i1:i2 + 1]
                away = (j - yc).astype(f32) ** 2 + (i - xc).astype(f32) ** 2
                near = np.where(away > search**2, -np.inf, near)
            top = int(np.nanargmax(near)) if not np.isnan(near).all() else 0
            if near.flat[top] > best:
                j, i = divmod(top, near.shape[1])
                imax, jmax = i1 + i, j1 + j
        self._xa = int(xa + (imax - float(xc)) + box.x1 - 1)
        self._xb = int(xb + (imax - float(xc)) + box.x1 - 1)
        self._ya = int(ya + (jmax - float(yc)) + box.y1 - 1)
        self._yb = int(yb + (jmax - float(yc)) + box.y1 - 1)

    def _mask(self, box: Box, ap: int, data: np.ndarray | None = None) -> np.ndarray:
        """ep_mask: 1 in the region, 2 in its background, 0 elsewhere. With `data`, the
        pixels outside minvalue and maxvalue are in neither."""
        s = self.settings
        xa, ya, xb, yb = self._xa, self._ya, self._xb, self._yb
        rad, buffer, width = f32(max(0.5, s.radius)), f32(s.buffer), f32(s.width)
        inner, outer = rad + buffer, rad + buffer + width
        i = np.arange(box.x1, box.x2 + 1)
        j = np.arange(box.y1, box.y2 + 1)
        if ap in (RECTANGLE, SQUARE):
            mask = self._rectangle(box)
        else:
            if ap == CIRCULAR:
                xc, yc = _nint(f32((xa + xb) / 2)), _nint(f32((ya + yb) / 2))
                r = ((j[:, None] - yc) ** 2 + (i[None, :] - xc) ** 2).astype(f32)
                rad, inner, outer = rad**2, inner**2, outer**2
            elif ap == CDIAG:
                d = f32(xb - xa) / f32(yb - ya) if yb != ya else f32(1)
                centre = np.trunc(f32(xa) + d * (j - ya).astype(f32))
                r = np.abs(i[None, :] - centre[:, None])
            else:
                d = f32(yb - ya) / f32(xb - xa) if xb != xa else f32(1)
                centre = np.trunc(f32(ya) + d * (i - xa).astype(f32))
                r = np.abs(j[:, None] - centre[None, :])
            mask = np.where(r <= rad, 1, np.where((r >= inner) & (r <= outer), 2, 0))
        if data is not None:
            mask = np.where(self._allowed(data), mask, 0)
        return mask

    def _allowed(self, data: np.ndarray) -> np.ndarray:
        low, high = self.settings.minvalue, self.settings.maxvalue
        out = np.ones(data.shape, bool)
        if low is not None:
            out &= data >= f32(low)
        if high is not None:
            out &= data <= f32(high)
        return out

    def _rectangle(self, box: Box) -> np.ndarray:
        buffer = f32(self.settings.buffer)
        both = buffer + f32(self.settings.width)

        def limits(a, b, first, last):
            low, high = max(first, min(a, b)), min(last, max(a, b))
            return (low, max(first, int(low - buffer)), max(first, int(low - both)),
                    high, min(last, int(high + buffer)), min(last, int(high + both)))

        x1a, x1b, x1c, x2a, x2b, x2c = limits(self._xa, self._xb, box.x1, box.x2)
        y1a, y1b, y1c, y2a, y2b, y2c = limits(self._ya, self._yb, box.y1, box.y2)
        i = np.arange(box.x1, box.x2 + 1)
        j = np.arange(box.y1, box.y2 + 1)
        mask = np.zeros((box.ny, box.nx), int)

        def span(n, low, high):
            return (n >= low) & (n <= high)

        mask[np.ix_(span(j, y1c, y2c), span(i, x1c, x2c))] = 2
        mask[np.ix_(span(j, y1b, y2b), span(i, x1b, x2b))] = 0
        mask[np.ix_(span(j, y1a, y2a), span(i, x1a, x2a))] = 1
        return mask

    # ---------------------------------------------------------- background

    def _fit(self, data: np.ndarray, mask: np.ndarray):
        """ep_gsfit: a polynomial surface, or the median as a constant one, through the
        background; None with fewer than 8 pixels."""
        background = mask == 2
        n = int(background.sum())
        if n <= 7:
            self.said.append("ERROR: Insufficient background points")
            return None
        ny, nx = data.shape
        xo, yo = self.settings.xorder, self.settings.yorder
        z = data
        if xo == 0 or yo == 0:
            values = np.sort(data[background])
            z = np.full(data.shape, values[(n + 1) // 2 - 1], f32)
            xo = yo = 1
        y, x = np.indices(data.shape) + 1
        while True:
            # A polynomial does not use its range, which gsinit wants longer than a pixel.
            surface = gsurfit.init("polynomial", xo, yo, gsurfit.XFULL, 1.0, max(nx, 2),
                                   1.0, max(ny, 2), real=True)
            if gsurfit.fit(surface, x.ravel(), y.ravel(), z.ravel(),
                           background.ravel().astype(f32)) == gsurfit.OK or xo == yo == 1:
                return surface
            xo, yo = max(1, xo - 1), max(1, yo - 1)

    def _noise(self, data: np.ndarray, mask: np.ndarray, level: np.ndarray | None) -> None:
        """ep_noise: gaussian noise, or with sigma INDEF residuals of the background
        picked at random, its lowest and highest tenths aside."""
        sigma = self.settings.sigma
        inside = np.argwhere(mask == 1)
        if sigma is not None:
            if sigma > 0:
                for j, i in inside:
                    data[j, i] += f32(sigma) * self._gauss()
            return
        if level is None:
            return
        background = mask == 2
        rest = np.sort((data - level)[background])
        n = rest.size
        if n < 10:
            return
        a, b = f32(f32(0.1) * f32(n) - f32(1)), f32(f32(0.8) * f32(n))
        for j, i in inside:
            data[j, i] += rest[int(a + b * artdata.urand(self._seed))]

    def _gauss(self) -> f32:
        if self._spare is not None:
            out, self._spare = self._spare, None
            return out
        while True:
            a = f32(2) * f32(artdata.urand(self._seed)) - f32(1)
            b = f32(2) * f32(artdata.urand(self._seed)) - f32(1)
            c = a * a + b * b
            if c <= 1:
                break
        d = f32(np.sqrt(f32(-2) * f32(np.log(c)) / c))
        self._spare = b * d
        return a * d

    # ---------------------------------------------------------- the changes

    def _reach(self) -> f32:
        s = self.settings
        return abs(f32(s.search)) + f32(s.buffer)

    def _background(self, ap: int) -> Box | None:
        margin = int(max(f32(5), self._reach() + f32(self.settings.width) + f32(1)))
        box = self._margin(margin, margin)
        if box is None:
            return None
        data = self._read(box)
        self._search(data, box, ap)
        mask = self._mask(box, ap, data)
        surface = self._fit(data, mask)
        if surface is None:
            return None
        level = evaluate(surface, data.shape)
        data[mask == 1] = level[mask == 1]
        self._noise(data, mask, level)
        return self._put(box, data, mask == 1)

    def _interpolate(self, ap: int, columns: bool) -> Box | None:
        margin = int(self._reach() + f32(1))
        box = self._margin(margin, 0) if columns else self._margin(0, margin)
        if box is None:
            return None
        data = self._read(box)
        self._search(data, box, ap)
        mask = self._mask(box, ap, data)
        done = np.zeros(mask.shape, bool)
        turn = (lambda a: a) if columns else np.transpose
        for values, kind, mark in zip(turn(data), turn(mask), turn(done), strict=True):
            inside, sky = np.flatnonzero(kind == 1), np.flatnonzero(kind == 2)
            if not inside.size:
                continue
            first, last = inside[0], inside[-1]
            low, high = sky[sky < first], sky[sky > last]
            at = np.arange(first, last + 1)
            if low.size and high.size:
                c, d = low[-1], high[0]
                a = values[c]
                b = (values[d] - a) / f32(d - c)
                values[at] = a + b * (at - c).astype(f32)
            elif low.size or high.size:
                values[at] = values[low[-1] if low.size else high[0]]
            else:
                continue
            mark[at] = True
        if not done.any():
            self.said.append("ERROR: Insufficient background points")
            return None
        if self.settings.sigma is not None:
            self._noise(data, np.where(done & (mask == 1), 1, 0), None)
        return self._put(box, data, done)

    def _small(self, ap: int):
        margin = int(max(f32(5), abs(f32(self.settings.search)) + f32(1)))
        box = self._margin(margin, margin)
        if box is None:
            return None, None
        data = self._read(box)
        self._search(data, box, ap)
        return box, self._mask(box, ap, data) == 1

    def _constant(self, ap: int) -> Box | None:
        box, inside = self._small(ap)
        if box is None:
            return None
        return self._put(box, np.full(inside.shape, f32(self.settings.value)), inside)

    def _input(self, ap: int) -> Box | None:
        box, inside = self._small(ap)
        if box is None or not inside.any():
            return None
        self._put(box, np.zeros(inside.shape, f32), inside)
        self._after[inside] = self.original[box.at][inside]     # as they were, unrounded
        self.data[box.at] = self._after
        return box

    def _move(self, ap: int, key: str) -> Box | None:
        """ep_move: the aperture at the first position, less its background, on the
        background at the second (m) or on what is there (n)."""
        margin = int(f32(self.settings.buffer) + f32(self.settings.width) + f32(1))
        target = self._xa, self._ya, self._xb, self._yb
        self._xa, self._ya, self._xb, self._yb = self._source
        source = self._margin(margin, margin)
        from_x, from_y = min(self._xa, self._xb), min(self._ya, self._yb)
        # The region and its background, whether or not they are in the image: one mask,
        # laid on both places.
        whole = Box(from_x - margin, max(self._xa, self._xb) + margin,
                    from_y - margin, max(self._ya, self._yb) + margin)
        full = self._mask(whole, ap)
        self._xa, self._ya, self._xb, self._yb = target
        box = None if source is None else self._margin(margin, margin)
        if box is None:
            return None
        dx = min(self._xa, self._xb) - from_x
        dy = min(self._ya, self._yb) - from_y

        def part(at: Box, x0: int, y0: int) -> np.ndarray:
            return full[at.y1 - y0:at.y2 - y0 + 1, at.x1 - x0:at.x2 - x0 + 1]

        there = Box(max(box.x1, whole.x1 + dx), min(box.x2, whole.x2 + dx),
                    max(box.y1, whole.y1 + dy), min(box.y2, whole.y2 + dy))
        taken, out = self._read(source), self._read(there)
        under = self._fit(taken, part(source, whole.x1, whole.y1))
        if under is None:
            return None
        moved = taken - evaluate(under, taken.shape)
        mask = part(there, whole.x1 + dx, whole.y1 + dy)
        base = out
        if key == "m":
            over = self._fit(out, mask)
            if over is None:
                return None
            base = evaluate(over, out.shape)
        # What of the two boxes is in the image at both places.
        x1, x2 = max(there.x1, source.x1 + dx), min(there.x2, source.x2 + dx)
        y1, y2 = max(there.y1, source.y1 + dy), min(there.y2, source.y2 + dy)
        result, inside = out.copy(), np.zeros(out.shape, bool)
        if x2 >= x1 and y2 >= y1:
            to = slice(y1 - there.y1, y2 - there.y1 + 1), slice(x1 - there.x1,
                                                                x2 - there.x1 + 1)
            of = (slice(y1 - dy - source.y1, y2 - dy - source.y1 + 1),
                  slice(x1 - dx - source.x1, x2 - dx - source.x1 + 1))
            result[to] = moved[of] + base[to]
            inside[to] = True
        return self._put(there, result, (mask == 1) & inside & self._allowed(out))

    def _replace(self, key: str) -> Box | None:
        """ep_replace: every pixel equal to the one at the cursor, or beyond it."""
        nl, nc = self.data.shape
        if not (1 <= self._xa <= nc and 1 <= self._ya <= nl):
            self.said.append("Pixel out of bounds")
            return None
        whole = self.data.dtype.kind in "iu" and self.data.dtype.itemsize > 2
        data = self.data if whole else self.data.astype(f32)
        here = data[self._ya - 1, self._xa - 1]
        hit = {"=": data == here, "<": data <= here, ">": data >= here}[key]
        hit &= self._allowed(data)
        hit &= data != (int(self.settings.value) if whole else f32(self.settings.value))
        if not hit.any():
            return None
        lines, columns = np.flatnonzero(hit.any(1)), np.flatnonzero(hit.any(0))
        box = Box(columns[0] + 1, columns[-1] + 1, lines[0] + 1, lines[-1] + 1)
        return self._put(box, np.full((box.ny, box.nx), f32(self.settings.value)), hit[box.at])

    # ---------------------------------------------------------- looking

    def _statistics(self, ap: int, pixels: bool) -> None:
        """ep_statistics; its box begins a little lower than it need, for it takes xb
        for yb, and the last digits of the fit follow."""
        margin = int(max(f32(5), self._reach() + f32(self.settings.width) + f32(1)))
        box = self._raster(min(self._xa, self._xb) - margin, max(self._xa, self._xb) + margin,
                           min(self._ya, self._yb, self._xb) - margin,
                           max(self._ya, self._yb) + margin)
        if box is None:
            return
        data = self._read(box)
        self._after = None
        self._box, self._before = box, self.data[box.at].copy()
        self._search(data, box, ap)
        mask = self._mask(box, ap)
        surface = self._fit(data, mask)
        level = np.zeros(data.shape, f32) if surface is None else evaluate(surface, data.shape)
        inside, sky = mask == 1, mask == 2
        x, y = _half(self._xa + self._xb), _half(self._ya + self._yb)
        if not inside.any() or not (box.x1 <= x <= box.x2 and box.y1 <= y <= box.y2):
            self.said.append("Pixel out of bounds")
            return
        flux = _total((data - level)[inside])
        area = int(inside.sum())
        line = (f"x={x} y={y} z={int(data[y - box.y1, x - box.x1])} "
                f"mean={_g(flux / f32(area))} area={area}")
        if sky.any() and surface is not None:
            n = f32(sky.sum())
            rest = (data - level)[sky]
            line += (f" sky={_g(_total(data[sky]) / n)} "
                     f"sigma={_g(np.sqrt(_total(rest * rest) / n))} nsky={int(n)}")
        self.said.append(line)
        if pixels:
            self._print(data, box)

    def _print(self, data: np.ndarray, box: Box) -> None:
        """ep_box."""
        x1, x2 = sorted((self._xa, self._xb))
        y1, y2 = sorted((self._ya, self._yb))
        if x2 - x1 + 1 <= 10:
            x1, x2 = x1 - 1, x2 + 1
        x1, x2 = max(box.x1, x1), min(box.x2, x2)
        y1, y2 = max(box.y1, y1 - 1), min(box.y2, y2 + 1)
        self.said.append("    " + "".join(f" {x:4d} " for x in range(x1, x2 + 1)))
        for y in range(y2, y1 - 1, -1):
            row = data[y - box.y1, x1 - box.x1:x2 - box.x1 + 1]
            self.said.append(f"{y:4d}" + "".join(
                " " + iraffmt.printf(float(v), "g", width=5).rjust(5) for v in row))

    def _look(self) -> None:
        margin = int(max(f32(5), self._reach() + f32(self.settings.width) + f32(1)))
        box = self._margin(margin, margin)
        if box is not None:
            self._box, self._before, self._after = box, self.data[box.at].copy(), None
            self._show_surface()

    def _show_surface(self) -> None:
        if self._before is None:
            self.said.append("No region defined")
        else:
            self.surface = (self._box, self._before.copy(),
                            None if self._after is None else self._after.copy())

    # ---------------------------------------------------------- colon commands

    def _shown(self, name: str) -> str:
        value = getattr(self.settings, name)
        if isinstance(value, bool):
            return "yes" if value else "no"
        return str(value) if isinstance(value, int | str) else _g(value)

    def _set(self, name: str, value) -> None:
        setattr(self.settings, name, value)
        if name in LOGGED:
            self.log.append(f":{name} {self._shown(name)}")

    def colon(self, text: str) -> None:
        """ep_colon."""
        self.typed.append(":" + text.lstrip(":"))
        words = text.lstrip(":").split()
        found = strdic(words[0], COLONS) if words else 0
        if not found:
            self.said.append("Unrecognized or ambiguous command")
            return
        name, value = COLONS[found - 1], words[1] if len(words) > 1 else None
        if name in ("input", "output", "write"):
            self._files(name, value)
        elif name in ("command", "display", "eparam", "graphics"):
            self.said.append(f":{name} is not here: harwood shows the image in its own "
                             "window, and the parameters are set one by one")
        elif name == "aperture":
            kind = strdic(value, APERTURES) if value else 0
            if kind:
                self._set(name, APERTURES[kind - 1])
            else:
                self.said.append("Unknown aperture type" if value
                                 else f"aperture {self.settings.aperture}")
        else:
            self._parameter(name, value)

    def _parameter(self, name: str, text: str | None) -> None:
        current = getattr(self.settings, name)
        value = None if text is None else _typed(name, text, current)
        if value is None or name == "width" and value < 1:
            self.said.append(f"{name} {self._shown(name)}")
        elif value == "INDEF":
            self._set(name, None)
        else:
            self._set(name, max(0, value) if name in ("xorder", "yorder") else value)

    def _files(self, name: str, value: str | None) -> None:
        if name == "input":
            if value is None:
                self.said.append(f"input {self.image}")
            elif value != self.image:
                self.next_image, self.done = value, True
        elif name == "output":
            if value is None:
                self.said.append(f"output {self.output}")
            elif value != self.image:
                if self.exists(value):
                    self.said.append(f"{self.image}: Output image {value} exists")
                else:
                    self.output = value
        else:
            target = value or self.output
            if value and self.exists(value):
                self.said.append(f"Image {value} exists")
            elif self.write is not None:
                self.said.append(f"output {self.write(target)}")


def _typed(name: str, text: str, current):
    """The value typed after a colon command; None for what is not one, as gargr's."""
    if isinstance(current, bool):
        answer = text.lower()
        return {"y": True, "yes": True, "+": True, "n": False, "no": False,
                "-": False}.get(answer)
    if text.upper() == "INDEF":
        return "INDEF" if name in ("minvalue", "maxvalue", "sigma") else None
    number = iraffmt.ctod(text)
    if number is None:
        return None
    return int(number) if isinstance(current, int) else float(f32(number))


def differs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Where two images are not the same; a NaN is the same as a NaN."""
    return (a != b) & ~((a != a) & (b != b))


def _total(values: np.ndarray) -> f32:
    """A sum in single precision, in order, as a loop makes it."""
    return np.add.accumulate(values.astype(f32), dtype=f32)[-1]


def evaluate(surface: gsurfit.Surface, shape: tuple[int, int]) -> np.ndarray:
    """gseval at every pixel of a subraster, whose first is (1, 1)."""
    ny, nx = shape
    xb = gsurfit._bases(surface.type, np.arange(1, nx + 1), surface.xorder, 0.0, 1.0, f32)
    yb = gsurfit._bases(surface.type, np.arange(1, ny + 1), surface.yorder, 0.0, 1.0, f32)
    total = np.zeros(shape, f32)
    at = 0
    for i in range(surface.yorder):
        line = np.zeros(nx, f32)
        for k in range(surface.xorder):
            line = line + surface.coeff[at] * xb[k]
            at += 1
        total = total + line[None, :] * yb[i][:, None]
    return total


def settings_from(params) -> Settings:
    """The Settings of a task's parameters, by name."""
    return Settings(**{f.name: getattr(params, f.name) for f in fields(Settings)
                       if hasattr(params, f.name)})
