"""starfocus's and psfmeasure's graphs, keys and colon commands.

From iraf-community 2.18, noao/obsutil/src/starfocus/stfgraph.x. See
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math

import numpy as np

from . import starfocus as stf
from .gpage import Page
from .iraffmt import printf
from .psfmeasure import SIZES, Group, Measures, Star

X1, X2, X3, X4 = 0.15, 0.47, 0.63, 0.95
LOW, HIGH = (0.10, 0.44), (0.54, 0.88)
NMAX = 5
HIGHLIGHT, OTHER, THICK = 2, 3, 4.0

KEYS = [
    ("a", "sizes and ellipticities over the field, at a focus"),
    ("b", "best focuses over the field"),
    ("e", "enclosed flux of each"),
    ("p", "radial profile of each"),
    ("g", "FWHM by the radius of each part of the flux"),
    ("f", "size and ellipticity against focus"),
    ("m", "against magnitude"),
    ("t", "against the distance to the field's centre"),
    ("z", "one measurement: its flux, its profile and its FWHM"),
    ("space", "the next focus or star"),
    ("i", "tell the one under the cursor"),
    ("d", "leave the star out"),
    ("x", "leave out, and then: i the image, s the star, f the focus, p the point"),
    ("u", "bring all back"),
    ("n", "make the enclosed flux 1 at the cursor"),
    ("o", "make it pass by the cursor, by another sky"),
    ("s", "magnitudes in the field, or not"),
    ("r", "draw again"),
    (":", "show level size scale radius xcenter ycenter overplot beta"),
    ("q", "quit, and log"),
]


def help_of(task: str) -> list[tuple[str, str]]:
    return [k for k in KEYS if task != "psfmeasure" or k[0] not in "bf"]


def _line(z1: float, z2: float, step: float = 0.1) -> np.ndarray:
    """z1, z1 + step... to z2, added up in single precision."""
    steps = np.full(max(int((z2 - z1) / step) + 3, 1), np.float32(step), np.float32)
    steps[0] = z1
    out = np.add.accumulate(steps, dtype=np.float32)
    return out[out <= z2]


class Session:
    """stf_graph. `key` takes a keystroke with the cursor in the coordinates of its graph, or
    ':' and the command; `page` is what is drawn, `said` what goes to the status line."""

    def __init__(self, sizes: Measures, heading: str = "") -> None:
        self.sizes, self.heading = sizes, heading
        self.current = self.nearest = sizes.best
        self.symbols = True
        self.done = False
        self.said = ""
        self.pending = False
        self.page = Page()
        self.shown = "f" if sizes.nfocus > 1 else "a" if sizes.nstars > 1 else "z"
        self._draw()

    # ------------------------------------------------------------ the keys

    def _mapped(self, key: str) -> str:
        """The graph a key gives, by how many stars and focuses there are."""
        stars, focuses = self.sizes.nstars > 1, self.sizes.nfocus > 1
        if stars and not focuses:
            return {"b": "a", "f": "m"}.get(key, key)
        if focuses and not stars:
            return "f" if key in "abmt" else key
        return key if stars else "z"

    def key(self, key: str, wx: float = 0.0, wy: float = 0.0, wcs: int = 0,
            command: str = "") -> None:
        if self.done:
            return
        self.said = ""
        if self.pending:
            self._leave_out(key)
        elif key == "q":
            self.done = True
        elif key == "?":
            self.said = "\n".join(f"{k:>5s}  {what}" for k, what in help_of(self.sizes.task))
        elif key == ":":
            if self._colon(command):
                self._redraw(self.current)
        elif key == "s":
            if self.shown in "ab":
                self.symbols = not self.symbols
                self._redraw(self.current)
        elif key == "u":
            if any(s.deleted for s in self.sizes.all):
                for star in self.sizes.all:
                    star.deleted = False
                self.sizes.fit()
                self._redraw(self.current)
        elif key == "r":
            self._redraw(self.current)
        elif key in ("n", "o"):
            if wcs == 7 and self.shown != "p":
                self.sizes.normalize(self.current, wx, wy if key == "o" else None)
                self.sizes.widths(self.current)
                self.sizes.levels(self.current)
                self.sizes.fit()
                self._redraw(self.current)
        elif key == " ":
            self._next(wcs)
        elif key in "abefgmptzdxi" and key:
            if key in "abefgmptz":
                key = self._mapped(key)
                if key == self.shown and key not in "egp":
                    return
            near = self._near(wx, wy, wcs)
            if key == self.shown and near is self.current and self.shown in "egp":
                return
            if key == "i":
                self.said = (self.sizes.group_title(self.sizes.star_of(near))
                             if self.shown == "b" else self.sizes.star_title(near))
            elif key == "d":
                self._delete(self.sizes.star_of(near).members if self.sizes.nstars > 1
                             else [near], near)
            elif key == "x":
                self.nearest, self.pending = near, True
                self.said = "Delete image, star, focus, or point? (i|s|f|p)"
            else:
                self.shown = key
                self._redraw(near)
        else:
            self.said = f"{key!r} does nothing here: ? lists the keys"

    def _redraw(self, star: Star) -> None:
        self.current = self.sizes.best if star.deleted else star
        self._draw()

    def _delete(self, stars: list[Star], near: Star) -> None:
        before = [s.deleted for s in stars]
        for star in stars:
            star.deleted = True
        if not self.sizes.kept():
            for star, was in zip(stars, before, strict=True):
                star.deleted = was
            self.said = "Nothing would be left: it stays"
            return
        self.sizes.fit()
        self._redraw(near)

    def _leave_out(self, key: str) -> None:
        groups = {"i": self.sizes.image_of, "s": self.sizes.star_of, "f": self.sizes.focus_of}
        if key not in ("i", "s", "f", "p"):
            self.said = "Delete image, star, focus, or point? (i|s|f|p)"
            return
        self.pending = False
        near = self.nearest
        self._delete([near] if key == "p" else groups[key](near).members, near)

    def _next(self, wcs: int) -> None:
        """The next focus, or the next of what the graph under the cursor shows."""
        sizes, now = self.sizes, self.current

        def after(members):
            at = members.index(now)
            return next(s for s in members[at + 1:] + members[:at + 1] if not s.deleted)

        near = now
        if self.shown in "amt":
            groups = sizes.focuses
            at = groups.index(sizes.focus_of(now))
            group = next(g for g in groups[at + 1:] + groups[:at + 1] if g.n)
            if group is groups[at]:
                return
            near = group.kept()[0]
        elif self.shown in "egpz":
            if wcs in (7, 8, 11):
                near = after(sizes.all)
            elif wcs in (9, 10):
                near = after((sizes.star_of if wcs == 9 else sizes.focus_of)(now).members)
                if near is now:
                    return
        else:
            return
        self._redraw(near)

    def _coordinates(self, star: Star, wcs: int):
        """Where a measurement is in a graph; None when it is not on it."""
        sizes = self.sizes
        if self.shown == "a":
            return {1: (star.x, star.y), 2: (star.x, star.width), 3: (star.width, star.y),
                    4: (star.x, star.ellip), 5: (star.ellip, star.y)}.get(wcs)
        if wcs in (1, 2):
            return star.focus, star.width if wcs == 1 else star.ellip
        value = star.width if wcs in (3, 5) else star.ellip
        if wcs in (3, 4):
            return sizes.magnitude(sizes.star_of(star).flux), value
        if wcs in (5, 6):
            return self._distance(star), value
        return None

    def _distance(self, star: Star) -> float:
        return math.hypot(star.x - self.sizes.xcenter, star.y - self.sizes.ycenter)

    def _near(self, wx: float, wy: float, wcs: int) -> Star:
        sizes, page = self.sizes, self.page

        def nearest(places):
            if not places or wcs not in page.graphs:
                return None
            px, py = page.on_page(wx, wy, wcs)
            far = []
            for (x, y), _ in places:
                a, b = page.on_page(x, y, wcs)
                far.append((a - px) ** 2 + (b - py) ** 2)
            return places[int(np.argmin(far))][1]

        if self.shown == "b":
            places = []
            for g in sizes.stars:
                first = g.members[0]
                where = {1: (first.x, first.y), 2: (first.x, g.width), 3: (g.width, first.y),
                         4: (first.x, g.focus), 5: (g.focus, first.y)}.get(wcs)
                if g.n and where:
                    places.append((where, g))
            group = nearest(places)
            return min(group.kept(), key=lambda s: s.width) if group else self.current
        if self.shown in "egp":
            if wcs not in (9, 10):
                return self.current
            kept = (sizes.star_of if wcs == 9 else sizes.focus_of)(self.current).kept()
            nx, ny = _layout(len(kept))
            ix, iy = max(1, min(nx, _nint(wx))), max(1, min(ny, _nint(wy)))
            at = (iy - 1) * nx + ix - 1
            return kept[at] if at < len(kept) else self.current
        stars = sizes.all if self.shown == "f" else sizes.focus_of(self.current).members
        places = [(self._coordinates(s, wcs), s) for s in stars if not s.deleted]
        return nearest([p for p in places if p[0]]) or self.current

    # ------------------------------------------------------------ the commands

    def _colon(self, text: str) -> bool:
        """stf_colon. True when there is something to draw again."""
        sizes = self.sizes
        words = text.split()
        names = ("show", "level", "size", "scale", "radius", "xcenter", "ycenter", "overplot",
                 "beta")
        found = [n for n in names if words and n.startswith(words[0].lower())]
        if len(found) != 1 and not (words and words[0] in names):
            self.said = "Unrecognized or ambiguous command"
            return False
        name, value = (words[0] if words[0] in names else found[0]), words[1:2]
        if name == "show":
            lines = [self.heading, *sizes.log()]
            if value:
                with open(value[0], "a", encoding="utf-8") as handle:
                    handle.write("\n".join(lines) + "\n")
                self.said = f"written to {value[0]}"
            else:
                self.said = "\n".join(lines)
            return False
        if not value:
            now = getattr(sizes, name)
            self.said = f"{name} " + (
                now if name == "size" else ("YES" if now else "NO") if name == "overplot"
                else "INDEF" if now is None else printf(float(now), "g", None))
            return False
        if name == "size":
            chosen = [s for s in SIZES if s.lower().startswith(value[0].lower())]
            if len(chosen) != 1:
                self.said = f"Invalid size type: one of {' '.join(SIZES)}"
                return False
            sizes.size = chosen[0]
            for star in sizes.all:
                sizes.choose(star)
                sizes.levels(star)
            sizes.fit()
            return True
        if name == "overplot":
            sizes.overplot = value[0].lower() in ("y", "yes", "+")
            return True
        try:
            number = None if value[0].upper() == "INDEF" else float(value[0])
        except ValueError:
            self.said = f"'{value[0]}' is not a number"
            return False
        if name in ("xcenter", "ycenter"):
            size = sizes.ncols if name == "xcenter" else sizes.nlines
            setattr(sizes, name, (size + 1) / 2 if number is None else number)
            return self.shown == "t"
        if number is None and name != "beta" or number is not None and (
                number <= 0 or name == "beta" and number < 1.1):
            self.said = f"{name} cannot be {value[0]}"
            return False
        if name == "level":
            sizes.level = max(0.05, min(0.95, number / 100 if number > 1 else number))
            for star in sizes.all:
                star.r = stf._radius(star.enclosed, star.np, sizes.level) * sizes.scale
                sizes.choose(star)
        elif name == "scale":
            sizes.rescale(number)
        elif name == "radius":
            points = int(stf.r2i(np.float32(number))) + 1
            fit = [s for s in sizes.all if points <= s.npmax]
            sizes.radius = number
            if len(fit) < len(sizes.all):
                self.said = (f"{len(sizes.all) - len(fit)} of {len(sizes.all)} were measured "
                             "in less, and stay as they are")
            for star in fit:
                star.np, star.radius = points, number
                sizes.normalize(star)
                sizes.widths(star)
                sizes.levels(star)
        else:
            sizes.beta = number
            for star in sizes.all:
                sizes.widths(star)
                sizes.levels(star)
        sizes.fit()
        return True

    # ------------------------------------------------------------ the pages

    def _star_name(self) -> str:
        now = self.current
        flux = self.sizes.star_of(now).flux
        return f"Star: x={now.x:.2f}, y={now.y:.2f}, m={self.sizes.magnitude(flux):.2f}"

    def _draw(self) -> None:
        sizes, now = self.sizes, self.current
        page = self.page = Page()
        stars, focuses = sizes.nstars > 1, sizes.nfocus > 1
        star, at = sizes.star_of(now), sizes.focus_of(now)

        def place(number, y, x=(X1, X4), over=False):
            page.graph(number)
            page.view(*x, *y)
            if over:
                page.fill()

        shown = self.shown if stars or focuses else "z"
        if not focuses and shown in "bf":
            shown = "a" if shown == "b" else "m"
        if not stars and shown in "abmt":
            shown = "f"
        if shown == "a":
            place(1, (LOW[0], HIGH[1]))
            self._field(sizes.focus_title(at), at.kept())
        elif shown == "b":
            place(1, (LOW[0], HIGH[1]))
            self._field("Best focus estimates for each star", None)
        elif shown in "fmt":
            first = {"f": 1, "m": 3, "t": 5}[shown]
            label = {"f": "Focus", "m": "Magnitude", "t": "Field radius"}[shown]
            place(first, HIGH)
            self._against(shown, False, "" if shown == "f" else sizes.focus_title(at), "",
                          sizes.size)
            place(first + 1, LOW, over=True)
            self._against(shown, True, "", label, "Ellipticity")
        elif shown == "z":
            place(7, HIGH, (X1, X2))
            self._flux("", "", "Enclosed flux")
            place(8, LOW, (X1, X2), over=True)
            self._profile("", "Radius", "Profile")
            place(11, HIGH, (X3, X4), over=True)
            self._by_level("", "Enclosed flux", "FWHM")
            page.width = 2.0
            page.text(0.5, 0.93, sizes.star_title(now), (0.5, 1.0), page=True)
        else:
            if focuses:
                place(9, HIGH)
                self._grid(shown, star, self._star_name(), True)
            else:
                place(10, HIGH)
                self._grid(shown, at, sizes.focus_title(at), False)
            if stars and focuses:
                place(10, LOW)
                self._grid(shown, at, sizes.focus_title(at), False)
            else:
                place(11 if shown == "g" else 7, LOW, over=True)
                title = sizes.star_title(now)
                if shown == "e":
                    self._flux(title, "Radius", "Enclosed flux")
                elif shown == "p":
                    self._profile(title, "Radius", "Profile")
                else:
                    self._by_level(title, "Enclosed flux", "FWHM")
        page.width = 2.0
        if self.heading:
            page.text(0.5, 0.99, self.heading, (0.5, 1.0), page=True)
        page.text(0.5, 0.96, sizes.title(), (0.5, 1.0), page=True)
        page.width = 1.0

    def _against(self, what: str, ellip: bool, title: str, xlabel: str, ylabel: str) -> None:
        """stf_g1: size or ellipticity against focus, magnitude or distance."""
        sizes, page = self.sizes, self.page
        number = {"f": 1, "m": 3, "t": 5}[what] + ellip
        kept = sizes.kept() if what == "f" else sizes.focus_of(self.current).kept()
        points = [self._coordinates(s, number) for s in kept]
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        ends = (0, 1) if ellip else (sizes.width, 1.5 * sizes.width)
        x1, x2, y1, y2 = min(xs), max(xs), min(*ys, *ends), max(*ys, *ends)
        dx, dy = 0.05 * (x2 - x1), 0.05 * (y2 - y1)
        x1, x2, y1, y2 = x1 - dx, x2 + dx, y1 - dy, y2 + dy
        page.window(x1, x2, y1, y2)
        page.axes(title, xlabel, ylabel)
        for x, y in points:
            page.mark(x, y, "cross", 2.0)
        page.ltype = 2
        if what == "f":
            page.line([sizes.focus] * 2, [y1, y2])
        if not ellip:
            page.line(page.limits[:2], [sizes.width] * 2)
        page.ltype = 1

    def _grid(self, what: str, group: Group, title: str, by_focus: bool) -> None:
        """stf_g2 to g5, g9 and g10: a cell for each of a star's focuses, or of a focus's
        stars, with its enclosed flux, its profile or its FWHM by level."""
        sizes, page, now = self.sizes, self.page, self.current
        kept = group.kept()
        nx, ny = _layout(len(kept))
        x1, x2, y1, y2 = whole = page.port
        dx, dy = (x2 - x1) / nx, (y2 - y1) / ny
        reach = float(stf.i2r(now.np))
        best = sizes.best
        if what == "e":
            limits, note = (-0.05, 1.05, -0.15 if by_focus else -0.2, 1.05), (-0.1, 0.0)
        elif what == "p":
            low = min(0.0, *(s.low for s in kept), *(s.low for s in sizes.kept()))
            high = max(0.0, *(s.high for s in sizes.kept()))
            limits, note = (-0.05, 1.05, low - 0.05 * (high - low),
                            high + 0.15 * (high - low)), (None, 1.0)
        else:
            width = now.mfwhm if sizes.size == "Radius" else now.width
            low, high = 0.9 * width, 1.1 * width
            for s in kept:
                a, b = _range(s.fwhms[1:18])
                low, high = min(low, a), max(high, b)
            span = high - low
            low, high = min(low, width - 0.2 * span), max(high, width + 0.2 * span)
            limits, note = (0.0, 1.0, low, high), (0.95 * high + 0.05 * low, 1.0)
        for k, s in enumerate(kept):
            ix, iy = k % nx, k // nx
            page.view(x1 + dx * ix, x1 + dx * (ix + 1), y1 + dy * (ny - 1 - iy),
                      y1 + dy * (ny - iy))
            page.window(*limits)
            if s is now:
                page.width, page.color = THICK, HIGHLIGHT
                page.frame(0.005)
                page.width, page.color = 1.0, 1
            page.frame()
            if what == "e":
                z = _line(1, s.np)
                page.line(np.r_[0, stf.i2r(z) / reach], np.r_[0, s.enclosed(z)])
            elif what == "p":
                z = _line(1, s.last)
                page.line(stf.i2r(z) / reach, s.derivative(z))
            else:
                page.line(np.linspace(0.1, 0.9, 17), s.fwhms[1:18])
            if sizes.overplot and s is not best and what != "g":
                self._over(what == "p", reach, 1 / reach)
            if note[0] is None:
                page.window(0, 1, 0, 1)
            height = 0.98 if note[0] is None else note[0]
            page.text(0.95, height, printf(s.width, "g", 3), (1.0, note[1]))
            if nx < NMAX and ny < NMAX:
                if not by_focus:
                    page.text(0.05, height, f"{int(s.x)} {int(s.y)}", (0.0, note[1]))
                else:
                    page.text(0.05, height, printf(s.focus, "g", 4), (0.0, note[1]))
        page.view(*whole)
        page.window(0.5, 0.5 + nx, 0.5 + ny, 0.5)
        page.axes(title, box=False)

    def _over(self, slope: bool, reach: float, by: float) -> None:
        """The narrowest's, in dashes, over another's."""
        page, best = self.page, self.sizes.best
        first = float(stf.i2r(1))
        last = float(stf.i2r(best.last)) if slope else reach
        step = 0.05 * (reach - first)
        page.color = HIGHLIGHT
        curve = best.derivative if slope else best.enclosed
        for r in np.arange(first, last + 1e-6, step):
            z1, z2 = float(stf.r2i(r)), float(stf.r2i(r + 0.7 * step))
            if z1 > 1 and z2 <= best.np:
                page.line([r * by, (r + 0.7 * step) * by],
                          [float(curve(z1)), float(curve(z2))])
        page.color = 1

    def _flux(self, title: str, xlabel: str, ylabel: str) -> None:
        """stf_g6: the enclosed flux, its size and the model's."""
        sizes, page, now = self.sizes, self.page, self.current
        scale = sizes.scale
        reach = float(stf.i2r(now.np))
        y1, y2 = -0.05, 1.05
        page.window(-0.5 * scale, (reach + 0.5) * scale, y1, y2)
        page.axes(title, xlabel, ylabel)
        whole, fine = np.arange(1, now.np + 1), _line(1, now.np)
        for x, y in zip(stf.i2r(whole) * scale, now.enclosed(whole), strict=True):
            page.mark(x, y, "plus", 2.0)
        page.line(np.r_[0, stf.i2r(fine) * scale], np.r_[0, now.enclosed(fine)])
        page.ltype = 2
        if sizes.size == "Radius":
            page.line([page.limits[0], now.width, now.width], [sizes.level, sizes.level, y1])
        else:
            page.line([now.width / 2] * 2, [y1, y2])
        page.ltype, page.color = 1, HIGHLIGHT
        r = np.r_[0, stf.i2r(fine) * scale]
        page.line(r, sizes.model(now, r)[1])
        page.color = 1
        if sizes.overplot and now is not sizes.best:
            self._over(False, reach, scale)

    def _profile(self, title: str, xlabel: str, ylabel: str) -> None:
        """stf_g7: the radial profile and the model's."""
        sizes, page, now = self.sizes, self.page, self.current
        scale = sizes.scale
        reach = float(stf.i2r(now.np))
        pad = 0.05 * (now.high - now.low)
        y1, y2 = now.low - pad, now.high + pad
        page.window(-0.5 * scale, (reach + 0.5) * scale, y1, y2)
        page.axes(title, xlabel, ylabel, ynumbers=False)
        whole, fine = np.arange(1, int(now.last) + 1), _line(1, now.last)
        for x, y in zip(stf.i2r(whole) * scale, now.derivative(whole), strict=True):
            page.mark(x, y, "plus", 2.0)
        page.line(stf.i2r(fine) * scale, now.derivative(fine))
        page.ltype = 2
        page.line([now.width / (1 if sizes.size == "Radius" else 2)] * 2, [y1, y2])
        page.ltype, page.color = 1, HIGHLIGHT
        r = stf.i2r(_line(1, now.np)) * scale
        page.line(r, sizes.model(now, r)[0])
        page.color = 1
        if sizes.overplot and now is not sizes.best:
            self._over(True, reach, scale)

    def _by_level(self, title: str, xlabel: str, ylabel: str) -> None:
        """stf_g8: the FWHM by the radius of each part of the flux."""
        sizes, page, now = self.sizes, self.page, self.current
        width = now.mfwhm if sizes.size == "Radius" else now.width
        low, high = _range(now.fwhms[1:18])
        low, high = min(low, 0.9 * width), max(high, 1.1 * width)
        page.window(0, 1, low, high)
        page.axes(title, xlabel, ylabel)
        level = np.linspace(0.1, 0.9, 17)
        page.line(level, now.fwhms[1:18])
        for x, y in zip(level, now.fwhms[1:18], strict=True):
            page.mark(x, y, "plus", 2.0)
        page.ltype = 2
        if sizes.size == "Radius":
            page.line([0, sizes.level, sizes.level], [width, width, low])
        else:
            page.line([0, 1], [width, width])
        page.ltype = 1

    def _field(self, title: str, stars: list[Star] | None) -> None:
        """stf_g11 and g12: the field, a circle as big as the size at each star, and beside
        it the size and the ellipticity, or the best focus, along each axis."""
        sizes, page = self.sizes, self.page
        if stars is None:
            rows = [(g.members[0].x, g.members[0].y, g.width, g.focus, g.flux,
                     g.focus < sizes.focus) for g in sizes.stars if g.n]
            other, label = [r[3] for r in rows], "Focus"
            low, high = min(other), max(other)
            low, high = low - 0.1 * (high - low), high + 0.1 * (high - low)
        else:
            rows = [(s.x, s.y, s.width, s.ellip, sizes.star_of(s).flux,
                     s.width < sizes.width) for s in stars]
            label, low, high = "Ellip", 0.0, 1.0
        widths = [r[2] for r in rows]
        rmin, rmax = min(*widths, sizes.width), max(*widths, 1.5 * sizes.width)
        rmin, rmax = rmin - 0.1 * (rmax - rmin), rmax + 0.1 * (rmax - rmin)
        x1, x2, y1, y2 = whole = page.port
        dx, dy = x2 - x1, y2 - y1
        nx, ny = sizes.ncols, sizes.nlines
        across, up = (x1 + 0.25 * dx, x1 + 0.75 * dx), (y1 + 0.25 * dy, y1 + 0.75 * dy)
        best = sizes.best.width

        def draw(number, x, y, window, pick, xlabel, ylabel, xnumbers, ynumbers, level):
            page.graph(number)
            page.view(*x, *y)
            page.fill()
            page.window(*window)
            page.axes("", xlabel, ylabel, xnumbers=xnumbers, ynumbers=ynumbers,
                      xcount=6 if x is across else 4, ycount=6 if y is up else 4)
            for row in rows:
                a, b = row[pick[0]], row[pick[1]]
                if self.symbols:
                    page.mark(a, b, ("plus", "cross"),
                              max(0.005, 0.03 * math.sqrt(row[4] / sizes.flux)))
                page.color = HIGHLIGHT if row[5] else OTHER
                page.mark(a, b, "circle", 0.010 * (1 + (min(2.0, row[2] / best) - 1) * 5))
                page.color = 1
            if level is not None:
                page.ltype = 2
                page.line(*level)
                page.ltype = 1

        beside = stars is None
        draw(2, across, (y1, y1 + 0.2 * dy), (1, nx, rmin, rmax), (0, 2), "Column", "",
             True, True, ([1, nx], [sizes.width] * 2))
        draw(3, (x1, x1 + 0.2 * dx), up, (rmin, rmax, 1, ny), (2, 1), sizes.size, "Line",
             True, True, ([sizes.width] * 2, [1, ny]))
        draw(4, across, (y1 + 0.8 * dy, y2), (1, nx, low, high), (0, 3), "", label,
             False, True, ([1, nx], [sizes.focus] * 2) if beside else None)
        draw(5, (x1 + 0.8 * dx, x2), up, (low, high, 1, ny), (3, 1), label, "",
             True, False, ([sizes.focus] * 2, [1, ny]) if beside else None)
        page.graph(1)
        page.view(*whole)
        page.axes(title, box=False)
        draw(1, across, up, (1, nx, 1, ny), (0, 1), "", "", False, False, None)


def _range(values) -> tuple[float, float]:
    low, high = float(np.min(values)), float(np.max(values))
    span = high - low
    return low - 0.05 * span, low + 1.05 * span


def _nint(value: float) -> int:
    return int(math.floor(abs(value) + 0.5)) * (1 if value >= 0 else -1)


def _layout(n: int) -> tuple[int, int]:
    """Columns and lines for n cells."""
    if n < 4:
        return n, 1
    nx = int(math.sqrt(n) + 0.5)
    if (n - 1) % (nx + 1) >= (n - 1) % nx:
        nx += 1
    return nx, (n - 1) // nx + 1
