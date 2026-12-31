"""specfocus's graphs and keys: which image and which sample the cursor is on, what is left
out, and the pages IRAF draws.

From iraf-community 2.18, noao/obsutil/src/specfocus/spfgraph.x. See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from . import specfocus as sf
from .gpage import Page
from .iraffmt import printf

f32 = np.float32
VX1, VX2 = 0.15, 0.95
LOW, HIGH = (0.10, 0.44), (0.54, 0.88)     # the bottom graph and the top one
NMAX = 5                                   # more samples than this are not labelled
HIGHLIGHT, THICK = 2, 4.0

HELP = [
    ("b", "best focus at each sample"),
    ("p", "profiles: all images at a sample, all samples of an image"),
    ("s", "spectra: all images at a sample, all samples of an image"),
    ("w", "widths against focus, and where on the image they are"),
    ("z", "one sample: its profile and its spectrum"),
    ("space", "tell the image and the sample under the cursor"),
    ("d", "leave out, and then: i the image, s the sample, p the point"),
    ("u", "bring back, and then: i, s or p"),
    ("r", "draw again"),
    ("q", "quit, and log"),
]


def _g(value) -> str:
    return "INDEF" if value is None else printf(float(value), "g", 3)


def _f(value) -> str:
    return "INDEF" if value is None else f"{value:.2f}"


class Session:
    """The state of spf_graph. `key` takes a keystroke with the cursor in the coordinates of
    the graph it is on; `page` is what is drawn, `said` what goes to the status line."""

    def __init__(self, frames: list[sf.Frame], average: sf.Frame, best: sf.Frame, lag: int,
                 heading: str = "") -> None:
        self.frames, self.average, self.best, self.lag = frames, average, best, lag
        self.heading = heading
        self.nx, self.ny = average.x[2], average.y[2]
        self.i, self.j = (self.nx + 1) // 2 - 1, (self.ny + 1) // 2 - 1
        self.k = frames.index(best)
        n = len(frames)
        if n < 3:
            self.across, self.down = n, 1
        else:
            self.across = int(math.sqrt(n) + 0.5)
            if n % (self.across + 1) >= n % self.across:
                self.across += 1
            self.down = (n - 1) // self.across + 1
        self.done = False
        self.said = ""
        self.pending = ""
        self.shown = "b"
        self.page = Page()
        self._draw("b")

    # ------------------------------------------------------------ the cursor

    def _sample(self, frames, deleted: bool, wx: float, wy: float, k: int):
        """spf_sample: the nearest sample to (wx, wy), 1 the first, that is or is not left
        out, in image k or in the nearest one that has any. None when there is none."""
        n = len(frames)
        at = k
        for step in range(2 * n + 1):
            at = at + step if step % 2 == 0 else at - step
            if not 0 <= at < n:
                continue
            found = [((i + 1 - wx) ** 2 + (j + 1 - wy) ** 2, j, i)
                     for j, row in enumerate(frames[at].samples)
                     for i, s in enumerate(row) if s.deleted == deleted]
            if found:
                _, j, i = min(found)
                return i, j, at
        return None

    def _go(self, deleted: bool, wx: float | None = None, wy: float | None = None) -> None:
        found = self._sample(self.frames, deleted, self.i + 1 if wx is None else wx,
                             self.j + 1 if wy is None else wy, self.k)
        if found:
            self.i, self.j, self.k = found

    def _locate(self, wx: float, wy: float, wcs: int, deleted: bool) -> None:
        """The image and the sample the cursor points at, by which graph it is on."""
        if wcs == 1:
            found = self._sample([self.average], deleted, wx, wy, 0)
            if found:
                self.i, self.j, _ = found
            focus = self.average.samples[self.j][self.i].focus
            self.k = 0
            near = [(abs(focus - s.focus), k) for k, s in
                    ((k, f.samples[self.j][self.i]) for k, f in enumerate(self.frames))
                    if s.deleted == deleted and focus is not None]
            if near:
                self.k = min(near)[1]
            self._go(deleted, wx, wy)
        elif wcs in (2, 6):
            self._go(deleted, wx, wy)
        elif wcs == 3:
            px, py = self.page.on_page(wx, wy, 3)
            near = []
            for k, frame in enumerate(self.frames):
                for j, row in enumerate(frame.samples):
                    for i, s in enumerate(row):
                        if s.deleted == deleted:
                            a, b = self.page.on_page(s.focus, s.width, 3)
                            near.append(((a - px) ** 2 + (b - py) ** 2, k, j, i))
            if near:
                _, self.k, self.j, self.i = min(near)
        elif wcs in (4, 5, 8):
            column = max(1, min(self.across, _nint(wx)))
            line = max(1, min(self.down, _nint(wy)))
            self.k = max(1, min(len(self.frames), (line - 1) * self.across + column)) - 1
            self._go(deleted)
            if wcs == 8:
                self._go(deleted, self.nx * (wx - _nint(wx) + 0.5) + 0.5,
                         -(self.ny + 1) * (wy - _nint(wy) + 0.5) + (self.ny + 1.5))

    # ------------------------------------------------------------ the keys

    def key(self, key: str, wx: float = 0.0, wy: float = 0.0, wcs: int = 0) -> None:
        if self.done:
            return
        self.said = ""
        if self.pending:
            self._leave_out(key)
            return
        if key == "q":
            self.done = True
        elif key == "?":
            self.said = "\n".join(f"{k:>5s}  {what}" for k, what in HELP)
        elif key in ("b", "p", "s", "w", "z", "r"):
            self._locate(wx, wy, wcs, False)
            self._draw(self.shown if key == "r" else key)
        elif key == " ":
            self._locate(wx, wy, wcs, False)
            self._tell(self.average if wcs == 1 else self.frames[self.k])
        elif key in ("d", "u"):
            self._locate(wx, wy, wcs, key == "u")
            self.pending = key
            self.said = ("Delete image, sample, or point?" if key == "d"
                         else "Undelete image, sample or point?") + " (i, s, p)"
        else:
            self.said = f"{key!r} does nothing here: ? lists the keys"

    def _tell(self, frame: sf.Frame) -> None:
        s = frame.samples[self.j][self.i]
        self.said = (f"Image {frame.image} at ({int(s.x)}, {int(s.y)}), "
                     f"Focus = {_g(s.focus)}, Width = {_f(s.width)}")
        if s.shift is not None and abs(s.shift) > 0.01:
            self.said += f", Shift = {_f(s.shift)}"

    def _leave_out(self, key: str) -> None:
        delete = self.pending == "d"
        if key not in "isp" or not key:
            self.said = ("Delete image, sample, or point?" if delete
                         else "Undelete image, sample or point?") + " (i, s, p)"
            return
        if not delete:
            self._go(True)
        samples = {"i": self.frames[self.k].flat(),
                   "s": [f.samples[self.j][self.i] for f in self.frames],
                   "p": [self.frames[self.k].samples[self.j][self.i]]}[key]
        before = [s.deleted for s in samples]
        for s in samples:
            s.deleted = delete
        self.pending = ""
        if all(s.deleted for f in self.frames for s in f.flat()):
            for s, was in zip(samples, before, strict=True):
                s.deleted = was
            self.said = "Nothing would be left: it stays"
            return
        if delete:
            self._go(False)
        self.best = sf.best_focus(self.frames, self.average) or self.best
        self._draw(self.shown)

    # ------------------------------------------------------------ the pages

    def _draw(self, key: str) -> None:
        self.shown = key
        page = self.page = Page()
        many, spread = len(self.frames) > 1, self.nx * self.ny > 1
        frame = self.frames[self.k]
        crowded = self.nx > NMAX or self.ny > NMAX

        def place(number: int, where: tuple[float, float], draw: Callable, *args,
                  over: bool = False) -> None:
            page.graph(number)
            page.view(VX1, VX2, *where)
            if over:
                page.fill()
            draw(page, *args)

        def zoom():
            place(7, HIGH, self._one_profile)
            place(9, LOW, self._one_spectrum, over=True)

        def below(number, draw):
            if crowded:
                place(1, LOW, self._spatial, frame, False, over=True)
            else:
                place(number, LOW, draw, over=True)

        if key == "z" or not (many or spread):
            zoom()
        elif many and spread:
            if key == "p":
                place(4, HIGH, self._profiles_of_images)
                below(2, self._profiles_of_samples)
            elif key == "s":
                place(5, HIGH, self._spectra_of_images)
                below(6, self._spectra_of_samples)
            elif key == "w":
                place(3, HIGH, self._widths)
                below(8, self._width_maps)
            else:
                place(1, (LOW[0], HIGH[1]), self._spatial, self.average, True)
        elif many:
            place(3, HIGH, self._widths)
            if key == "s":
                place(5, LOW, self._spectra_of_images, over=True)
            else:
                place(4, LOW, self._profiles_of_images)
        else:
            place(2, HIGH, self._profiles_of_samples)
            place(6, LOW, self._spectra_of_samples, over=True)
        page.width, page.color, page.ltype = 2.0, 1, 1
        if self.heading:
            page.text(0.5, 0.99, self.heading, (0.5, 1.0), page=True)
        page.text(0.5, 0.96, f"Best Average Focus at {_g(self.average.focus)} with Width of "
                  f"{_g(self.average.width)} at {int(f32(100) * f32(self.average.level))}% "
                  "of Peak", (0.5, 1.0), page=True)

    def _spatial(self, page: Page, frame: sf.Frame, sides: bool) -> None:
        """spf_g1: a circle at each sample as big as its width, and along the sides, with
        `sides`, the focus and the shift of each."""
        nx, ny = self.nx, self.ny
        wx1, wy1 = frame.x[0], frame.y[0]
        wx2, wy2 = wx1 + (nx + 0.3) * frame.x[1], wy1 + ny * frame.y[1]
        good = [(i, j, s) for j, row in enumerate(frame.samples, 1)
                for i, s in enumerate(row, 1) if not s.deleted]

        def span(values):
            return min(values), max(values)

        ww1, ww2 = span([s.width for *_, s in good])
        wf1, wf2 = span([s.focus for *_, s in good])
        wp1, wp2 = span([s.shift for *_, s in good])
        ww2 = max(2.0, ww2 - ww1)

        def size(s):
            return 0.008 * (1 + (s.width - ww1) / ww2 * 3)

        x1, x2, y1, y2 = page.port
        dx, dy = x2 - x1, y2 - y1
        vx = [[x1, x1 + 0.20 * dx], [x1 + 0.25 * dx, x1 + 0.75 * dx], [x1 + 0.80 * dx, x2]]
        vy = [[y1, y1 + 0.20 * dy], [y1 + 0.25 * dy, y1 + 0.75 * dy], [y1 + 0.80 * dy, y2]]
        z = abs((wf1 + wf2) / 2) or max(abs(wf1), abs(wf2)) or 1.0
        focus = sides and abs(wf2 - wf1) / z > 0.01
        shift = sides and abs(wp2 - wp1) > 0.05
        if not focus:
            vx[1][0], vy[1][0] = x1, y1
        if not shift:
            vx[1][1], vy[1][1] = x2, y2
        if nx == 1:
            vy[1] = [y1, y2]
        if ny == 1:
            vx[1] = [x1, x2]
        names = (("Column (Dispersion)", "Line (Slit)") if frame.axis == 1
                 else ("Column (Slit)", "Line (Dispersion)"))

        def side(what: str, low: float, high: float, label: str, level: float, k: int):
            pad = 0.05 * (high - low)
            low, high = low - pad, high + pad
            for columns in (True, False):
                n = nx if columns else ny
                if n < 2:
                    continue
                if columns:
                    page.view(*vx[1], *vy[k])
                    page.fill()
                    page.window(wx1, wx2, low, high)
                    page.axes("", names[0] if k == 0 else "", label, xnumbers=k == 0,
                              ycount=3)
                    page.window(0.5, 0.8 + nx, low, high)
                else:
                    page.view(*vx[k], *vy[1])
                    page.fill()
                    page.window(low, high, wy1, wy2)
                    page.axes("", label, names[1] if k == 0 else "", ynumbers=k == 0,
                              xcount=3)
                    page.window(low, high, 0.5, 0.5 + ny)
                along, means = [], []
                for at in range(1, n + 1):
                    here = [s for i, j, s in good if (i if columns else j) == at]
                    for s in here:
                        v = getattr(s, what)
                        page.mark(*((at, v) if columns else (v, at)), "circle", size(s))
                    if here:
                        along.append(at)
                        means.append(sum(getattr(s, what) for s in here) / len(here))
                if len(along) > 1:
                    page.line(*((along, means) if columns else (means, along)))
                page.ltype = 2
                ends = [0.5, 0.8 + nx if columns else 0.5 + ny]
                page.line(*((ends, [level] * 2) if columns else ([level] * 2, ends)))
                page.ltype = 1

        if focus:
            side("focus", wf1, wf2, "Focus", frame.focus, 0)
        if shift:
            side("shift", wp1, wp2, "Shift", 0.0, 2)

        page.view(*vx[1], *vy[1])
        page.fill()
        page.window(wx1, wx2, wy1, wy2)
        left, bottom = vx[1][0] == x1, vy[1][0] == y1
        page.axes("", names[0] if bottom else "", names[1] if left else "", xnumbers=bottom,
                  ynumbers=left)
        page.window(0.5, 0.8 + nx, 0.5, 0.5 + ny)
        for i, j, s in good:
            page.mark(i, j, "circle", size(s))
            if (i - 1, j - 1) == (self.i, self.j):
                page.color = HIGHLIGHT
                page.mark(i, j, "box", -0.8)
                page.color = 1
            if abs(wp2 - wp1) > 0.05:
                z = 0.25 * s.shift / max(abs(wp1), abs(wp2))
                page.line(*(([i, i + z], [j, j]) if frame.axis == 1 else ([i, i], [j, j + z])))
        if nx <= 3 and ny <= 3:
            for i, j, s in good:
                page.text(i + 0.2, j + 0.2, _g(s.focus))
                page.text(i + 0.2, j - 0.2, _f(s.width))
                if abs(s.shift) >= 0.01:
                    page.text(i + 0.2, j, _f(s.shift))
        title = ("Best Focus at Each Sample" if frame is self.average
                 else f"Image {frame.image} with Focus {_g(frame.focus)}")
        # IRAF's window for the cursor stays that of the middle graph.
        page.text((x1 + x2) / 2, y2 + 0.008, title, (0.5, 0.0), page=True)

    def _lags(self) -> int:
        return min(self.lag, _nint(3 * self.average.width))

    def _curve(self, page: Page, s: sf.Sample, other: sf.Sample | None, reach: float,
               p: float, scale: float = 1.0) -> None:
        """A profile: a + at each lag and the spline between, moved by p; and the best
        image's, moved as much."""
        z1, z2 = max(-reach, -reach - p), min(reach, reach - p)

        def at(sample, x):
            x = np.asarray(x, f32)
            return sf._at(sample.profile, np.clip(x / f32(scale) + f32(self.lag + 1), 1,
                                                  2 * self.lag + 1).astype(f32))

        whole = np.arange(_nint(z1 / scale), _nint(z2 / scale) + 1) * scale
        for x, y in zip(whole, at(s, whole), strict=True):
            page.mark(x + p, y, "plus", 2.0)
        fine = np.arange(int((z2 - z1) / (0.1 * scale) + 1e-4) + 1) * 0.1 * scale + z1
        page.line(fine + p, at(s, fine))
        if other is not None:
            page.line(fine + p, at(other, fine))

    def _cell(self, page: Page, box, chosen: bool) -> None:
        page.view(*box)
        if chosen:
            page.color, page.width = HIGHLIGHT, THICK
            page.frame(0.005)
            page.color, page.width = 1, 1.0
        page.frame()

    def _note(self, page: Page, s: sf.Sample, left=None, middle=None, right=None) -> None:
        """spf_label, along the top of the cell."""
        x1, x2, _, y2 = page.port
        for x, text, anchor in ((x1 + 0.01, left, 0.0), ((x1 + x2) / 2, middle, 0.5),
                                (x2 - 0.01, right, 1.0)):
            if text is not None:
                page.text(x, y2 - 0.01, text, (anchor, 1.0), page=True)

    def _cells(self, page: Page, nx: int, ny: int, down: bool):
        """The boxes of a grid in the viewport: line 1 at the top with `down`."""
        x1, x2, y1, y2 = page.port
        dx, dy = (x2 - x1) / nx, (y2 - y1) / ny
        for j in range(ny):
            for i in range(nx):
                at = ny - 1 - j if down else j
                yield i, j, (x1 + i * dx, x1 + (i + 1) * dx, y1 + at * dy, y1 + (at + 1) * dy)

    def _images(self, page: Page, title: bool = True):
        """A cell for each image, with its title above; then the window of the cursor."""
        whole = page.port
        (x1, dx, _), (y1, dy, _) = self.average.x, self.average.y
        i, j = self.i, self.j
        if title and self.nx * self.ny > 1:
            page.axes(f"All Images at Sample [{x1 + i * dx}:{x1 + (i + 1) * dx - 1},"
                      f"{y1 + j * dy}:{y1 + (j + 1) * dy - 1}]", box=False)
        cells = self._cells(page, self.across, self.down, True)
        for frame, (_, _, box) in zip(self.frames, cells, strict=False):
            yield frame, box
        page.view(*whole)
        page.window(0.5, 0.5 + self.across, 0.5 + self.down, 0.5)

    def _samples(self, page: Page):
        whole = page.port
        frame = self.frames[self.k]
        page.axes(f"Image {frame.image} with Focus {_g(frame.focus)}", ticks_=False)
        for i, j, box in self._cells(page, self.nx, self.ny, False):
            yield i, j, frame.samples[j][i], box
        page.view(*whole)
        page.window(0.5, 0.5 + self.nx, 0.5, 0.5 + self.ny)

    def _profile_cell(self, page, s, other, box, chosen, small, three) -> None:
        reach = self._lags()
        page.window(-reach, reach, -0.05, 1.55)
        self._cell(page, box, chosen)
        if s.deleted:
            return
        self._curve(page, s, other, reach, math.sqrt(2.0) * s.shift)
        page.ltype = 3
        page.line([0, 0], [0, 1])
        page.ltype = 1
        if small:
            self._labels(page, s, three)

    def _labels(self, page, s, three) -> None:
        shift = _f(s.shift) if abs(s.shift) >= 0.01 else None
        if three:
            self._note(page, s, _f(s.width), shift, _g(s.focus))
        else:
            self._note(page, s, _f(s.width), None, shift)

    def _profiles_of_samples(self, page: Page) -> None:
        """spf_g2."""
        small = self.nx <= NMAX and self.ny <= NMAX
        same = self.frames[self.k] is self.best
        for i, j, s, box in self._samples(page):
            self._profile_cell(page, s, None if same else self.best.samples[j][i], box,
                               (i, j) == (self.i, self.j), small, False)

    def _profiles_of_images(self, page: Page) -> None:
        """spf_g4."""
        small = self.across <= NMAX and self.down <= NMAX
        for frame, box in self._images(page):
            self._profile_cell(page, frame.samples[self.j][self.i],
                               None if frame is self.best
                               else self.best.samples[self.j][self.i], box,
                               frame is self.frames[self.k], small, True)

    def _spectrum_cell(self, page, s, box, chosen, small, three) -> None:
        low, high = float(s.spectrum.min()), float(s.spectrum.max())
        page.window(0, 1, low, low + (high - low) * 1.5)
        self._cell(page, box, chosen)
        if s.deleted:
            return
        page.line(np.linspace(0, 1, s.spectrum.size), s.spectrum)
        if small:
            self._labels(page, s, three)

    def _spectra_of_images(self, page: Page) -> None:
        """spf_g5."""
        small = self.across <= NMAX and self.down <= NMAX
        for frame, box in self._images(page):
            self._spectrum_cell(page, frame.samples[self.j][self.i], box,
                                frame is self.frames[self.k], small, True)

    def _spectra_of_samples(self, page: Page) -> None:
        """spf_g6."""
        small = self.nx <= NMAX and self.ny <= NMAX
        for i, j, s, box in self._samples(page):
            self._spectrum_cell(page, s, box, (i, j) == (self.i, self.j), small, False)

    def _widths(self, page: Page) -> None:
        """spf_g3: the width of every sample against its focus."""
        good = [(k, i, j, s) for k, f in enumerate(self.frames)
                for j, row in enumerate(f.samples) for i, s in enumerate(row)
                if not s.deleted]
        fx = [s.focus for *_, s in good]
        fy = [s.width for *_, s in good]
        dx, dy = 0.05 * (max(fx) - min(fx)), 0.05 * (max(fy) - min(fy))
        x1, x2, y1, y2 = min(fx) - dx, max(fx) + dx, min(fy) - dy, max(fy) + dy
        page.window(x1, x2, y1, y2)
        page.axes("Profile Width vs. Focus")
        for k, i, j, s in good:
            here = k == self.k
            if here and (i, j) == (self.i, self.j):
                page.color = HIGHLIGHT
                page.mark(s.focus, s.width, ("plus", "box"), 3.0)
                page.color = 1
            else:
                page.mark(s.focus, s.width, "plus" if here else "cross", 2.0)
        line = [s for f in self.frames for s in [f.samples[self.j][self.i]] if not s.deleted]
        page.ltype = 3
        if len(line) > 1:
            page.line([s.focus for s in line], [s.width for s in line])
        page.ltype = 2
        page.line([self.average.focus] * 2, [y1, y2])
        page.line([x1, x2], [self.average.width] * 2)
        page.ltype = 1

    def _width_maps(self, page: Page) -> None:
        """spf_g8: for each image, a circle at each sample as big as its width, and a + in
        the image nearest to that sample's best focus."""
        good = [s for f in self.frames for s in f.flat() if not s.deleted]
        z1 = min(s.width for s in good)
        z2 = max(2.0, max(s.width for s in good) - z1)
        nearest = {}
        for j, row in enumerate(self.average.samples):
            for i, s in enumerate(row):
                near = [(abs(f.samples[j][i].focus - s.focus), k)
                        for k, f in enumerate(self.frames)
                        if not s.deleted and not f.samples[j][i].deleted]
                if near:
                    nearest[i, j] = min(near)[1]
        small = self.across <= NMAX and self.down <= NMAX
        for k, (frame, box) in enumerate(self._images(page, title=False)):
            page.window(0.5, 0.5 + self.nx, 0.5, 1.5 + self.ny)
            self._cell(page, box, k == self.k)
            for j, row in enumerate(frame.samples):
                for i, s in enumerate(row):
                    if s.deleted:
                        continue
                    size = 0.008 * (1 + (s.width - z1) / z2 * 3)
                    page.mark(i + 1, j + 1, "circle", size)
                    if nearest.get((i, j)) == k:
                        page.mark(i + 1, j + 1, "plus", size)
                    if (i, j, k) == (self.i, self.j, self.k):
                        page.color = HIGHLIGHT
                        page.mark(i + 1, j + 1, "box", -0.8)
                        page.color = 1
            if small:
                self._note(page, s, right=_g(frame.focus))

    def _one_profile(self, page: Page) -> None:
        """spf_g7."""
        frame = self.frames[self.k]
        s = frame.samples[self.j][self.i]
        scale = 1 / math.sqrt(2.0)
        width = self.average.width if frame.width is None else frame.width
        reach = scale * min(self.lag, _nint(3 * width))
        page.window(-reach, reach, -0.05, 1.05)
        title = (f"{frame.image} at ({int(s.x)}, {int(s.y)}), Focus {_g(s.focus)}, "
                 f"Width {_f(s.width)}")
        if abs(s.shift) > 0.01:
            title += f", Shift {_f(s.shift)}"
        page.axes(title, "Pixel", "Correlation")
        if s.deleted:
            return
        other = None if frame is self.best else self.best.samples[self.j][self.i]
        self._curve(page, s, other, reach, s.shift, scale)
        page.ltype = 3
        page.line([0, 0], [-0.05, 1.05])
        page.ltype = 1

    def _one_spectrum(self, page: Page) -> None:
        """spf_g9."""
        frame = self.frames[self.k]
        s = frame.samples[self.j][self.i]
        first, size, _ = frame.x if frame.axis == 1 else frame.y
        x1 = first + (self.i if frame.axis == 1 else self.j) * size
        x2 = x1 + size - 1
        page.window(x1, x2, float(s.spectrum.min()), float(s.spectrum.max()))
        page.axes("", "Column" if frame.axis == 1 else "Line")
        if not s.deleted:
            page.line(np.arange(x1, x2 + 1), s.spectrum)


def _nint(value: float) -> int:
    return int(math.floor(abs(value) + 0.5)) * (1 if value >= 0 else -1)
