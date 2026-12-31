"""A page of several graphs, as IRAF's tasks lay them out with GIO: viewports on a page that
goes from 0 to 1 both ways, each with its window, and numbered, so that a cursor on the page
can be read in the coordinates of the graph under it.

What is drawn is kept as strokes in page coordinates, in order; `svg` writes them, and
viewer/page_panel.py paints the same ones in the window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
from pathlib import Path

import numpy as np

from .graph import DASHES, SHAPES, _color, _label, mark_size, ticks

WIDTH, HEIGHT = 960, 720
#: Page units of a tick.
TICK = 0.008


@dataclass
class Item:
    """One stroke: "line", "fill" or "text", in page coordinates."""

    kind: str
    x: np.ndarray
    y: np.ndarray
    clip: tuple[float, float, float, float] | None = None
    ltype: int = 1
    color: int = 1
    width: float = 1.0
    text: str = ""
    anchor: tuple[float, float] = (0.0, 0.5)     # 0 left or bottom, 1 right or top
    angle: float = 0.0


@dataclass
class Page:
    """gopen's page. view and window set where what follows is drawn, and what the numbered
    graph `wcs` is left with is what a cursor on it is read by."""

    items: list[Item] = field(default_factory=list)
    graphs: dict[int, tuple] = field(default_factory=dict)
    wcs: int = 0
    port: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0)
    limits: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0)
    ltype: int = 1
    color: int = 1
    width: float = 1.0

    # ---- where
    def graph(self, number: int) -> None:
        self.wcs = number

    def view(self, x1: float, x2: float, y1: float, y2: float) -> None:
        self.port = (float(x1), float(x2), float(y1), float(y2))
        self.graphs[self.wcs] = (self.port, self.limits)

    def window(self, x1: float, x2: float, y1: float, y2: float) -> None:
        if x1 == x2:
            x1, x2 = x1 - max(abs(x1) * 0.01, 0.01), x2 + max(abs(x2) * 0.01, 0.01)
        if y1 == y2:
            y1, y2 = y1 - max(abs(y1) * 0.01, 0.01), y2 + max(abs(y2) * 0.01, 0.01)
        self.limits = (float(x1), float(x2), float(y1), float(y2))
        self.graphs[self.wcs] = (self.port, self.limits)

    @staticmethod
    def _to_page(x, y, port, limits):
        (vx1, vx2, vy1, vy2), (x1, x2, y1, y2) = port, limits
        return (vx1 + (np.asarray(x, float) - x1) / (x2 - x1) * (vx2 - vx1),
                vy1 + (np.asarray(y, float) - y1) / (y2 - y1) * (vy2 - vy1))

    def on_page(self, x, y, number: int | None = None):
        port, limits = (self.port, self.limits) if number is None else self.graphs[number]
        return self._to_page(x, y, port, limits)

    def read(self, px: float, py: float) -> tuple[float, float, int]:
        """A place on the page as a cursor gives it: x, y and the number of the graph it is
        on, or of the nearest one."""
        def away(number):
            vx1, vx2, vy1, vy2 = self.graphs[number][0]
            return np.hypot(max(vx1 - px, 0, px - vx2), max(vy1 - py, 0, py - vy2))

        numbers = [n for n in self.graphs if n]
        if not numbers:
            return px, py, 0
        number = min(numbers, key=away)
        (vx1, vx2, vy1, vy2), (x1, x2, y1, y2) = self.graphs[number]
        return (x1 + (px - vx1) / (vx2 - vx1) * (x2 - x1),
                y1 + (py - vy1) / (vy2 - vy1) * (y2 - y1), number)

    # ---- what
    def line(self, x, y, clip: bool = True) -> None:
        px, py = self.on_page(x, y)
        self.items.append(Item("line", np.atleast_1d(px), np.atleast_1d(py),
                               self.port if clip else None, self.ltype, self.color,
                               self.width))

    def fill(self) -> None:
        """The viewport painted over with the page's ground."""
        x1, x2, y1, y2 = self.port
        self.items.append(Item("fill", np.array([x1, x2]), np.array([y1, y2])))

    def frame(self, inset: float = 0.0) -> None:
        """The viewport's border, drawn that much inside it."""
        x1, x2, y1, y2 = self.port
        x1, x2, y1, y2 = x1 + inset, x2 - inset, y1 + inset, y2 - inset
        self.items.append(Item("line", np.array([x1, x2, x2, x1, x1]),
                               np.array([y1, y1, y2, y2, y1]), None, self.ltype, self.color,
                               self.width))

    def mark(self, x: float, y: float, kinds, xsize: float, ysize: float | None = None):
        """gmark: under 0, the size is in the window's units; from 1 up, one of the standard
        sizes; between, in the page's, along x. All but the first as high as wide."""
        px, py = self.on_page(x, y)
        (vx1, vx2, vy1, vy2), (x1, x2, y1, y2) = self.port, self.limits
        wide = mark_size(xsize, 1.0, abs((vx2 - vx1) / (x2 - x1)))
        high = mark_size(xsize if ysize is None else ysize, 1.0,
                         abs((vy2 - vy1) / (y2 - y1)))
        if xsize >= 1:
            wide *= HEIGHT / WIDTH
        elif xsize > 0:
            high *= WIDTH / HEIGHT
        for kind in (kinds,) if isinstance(kinds, str) else kinds:
            ux, uy = (np.asarray(v, float) for v in SHAPES[kind])
            self.items.append(Item("line", px + (ux - 0.5) * wide, py + (uy - 0.5) * high,
                                   self.port, 1, self.color, self.width))

    def text(self, x: float, y: float, text: str, anchor=(0.0, 0.5), page: bool = False,
             angle: float = 0.0) -> None:
        px, py = (x, y) if page else self.on_page(x, y)
        self.items.append(Item("text", np.array([float(px)]), np.array([float(py)]),
                               color=self.color, width=self.width, text=str(text),
                               anchor=anchor, angle=angle))

    def axes(self, title: str = "", xlabel: str = "", ylabel: str = "", ticks_: bool = True,
             xnumbers: bool = True, ynumbers: bool = True, xcount: int = 6, ycount: int = 6,
             box: bool = True) -> None:
        """glabax: the border, its ticks and their numbers, the labels and the title."""
        x1, x2, y1, y2 = self.port
        if box:
            self.frame()
        if box and ticks_:
            for low, high, count, numbers, along in (
                    (*self.limits[:2], xcount, xnumbers, True),
                    (*self.limits[2:], ycount, ynumbers, False)):
                for value in ticks(*sorted((low, high)), count):
                    if along:
                        a, _ = self.on_page(value, self.limits[2])
                        ends = [(a, a), (y1, y1 + TICK), (y2, y2 - TICK)]
                        pairs = [(ends[0], ends[1]), (ends[0], ends[2])]
                    else:
                        _, b = self.on_page(self.limits[0], value)
                        pairs = [((x1, x1 + TICK), (b, b)), ((x2, x2 - TICK), (b, b))]
                    for px, py in pairs:
                        self.items.append(Item("line", np.array(px, float),
                                               np.array(py, float)))
                    if numbers and along:
                        self.text(a, y1 - 0.008, _label(value), (0.5, 1.0), page=True)
                    elif numbers:
                        self.text(x1 - 0.008, b, _label(value), (1.0, 0.5), page=True)
        if xlabel:
            self.text((x1 + x2) / 2, y1 - (0.034 if xnumbers else 0.012), xlabel, (0.5, 1.0),
                      page=True)
        if ylabel:
            self.text(x1 - (0.075 if ynumbers else 0.02), (y1 + y2) / 2, ylabel, (0.5, 0.0),
                      page=True, angle=90)
        if title:
            self.text((x1 + x2) / 2, y2 + 0.008, title, (0.5, 0.0), page=True)

    # ---- the file
    def svg(self) -> str:
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
               f'width="{WIDTH}" height="{HEIGHT}" font-family="sans-serif" font-size="12">',
               f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#fff"/>']
        clips: dict[tuple, str] = {}
        for item in self.items:
            x, y = item.x * WIDTH, (1 - item.y) * HEIGHT
            if item.kind == "fill":
                out.append(f'<rect x="{x[0]:.1f}" y="{y[1]:.1f}" width="{x[1] - x[0]:.1f}" '
                           f'height="{y[0] - y[1]:.1f}" fill="#fff"/>')
            elif item.kind == "text":
                anchor = {0.0: "start", 0.5: "middle", 1.0: "end"}[item.anchor[0]]
                drop = {0.0: 0, 0.5: 4, 1.0: 11}[item.anchor[1]]
                turn = (f' transform="rotate({-item.angle:g} {x[0]:.1f} {y[0]:.1f})"'
                        if item.angle else "")
                out.append(f'<text x="{x[0]:.1f}" y="{y[0] + drop:.1f}" fill="#222" '
                           f'text-anchor="{anchor}"{turn}>{escape(item.text)}</text>')
            elif item.ltype:
                clip = ""
                if item.clip is not None:
                    name = clips.get(item.clip)
                    if name is None:
                        name = clips[item.clip] = f"port{len(clips)}"
                        vx1, vx2, vy1, vy2 = item.clip
                        out.append(f'<defs><clipPath id="{name}"><rect x="{vx1 * WIDTH:.1f}" '
                                   f'y="{(1 - vy2) * HEIGHT:.1f}" '
                                   f'width="{(vx2 - vx1) * WIDTH:.1f}" '
                                   f'height="{(vy2 - vy1) * HEIGHT:.1f}"/></clipPath></defs>')
                    clip = f' clip-path="url(#{name})"'
                dash = DASHES.get(item.ltype, "")
                dash = f' stroke-dasharray="{dash}"' if dash else ""
                for a, b in pieces(x, y):
                    points = " ".join(f"{p:.2f},{q:.2f}" for p, q in zip(a, b, strict=True))
                    out.append(f'<polyline fill="none" stroke="{_color(item.color)}" '
                               f'stroke-width="{0.6 + 0.6 * item.width:.1f}"{dash}{clip} '
                               f'points="{points}"/>')
        return "\n".join([*out, "</svg>"])

    def write(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.svg() + "\n", encoding="utf-8")
        return path


def pieces(x, y):
    """A line's runs between the places where the pen lifts (NaN)."""
    good = np.isfinite(x) & np.isfinite(y)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], good.astype(int), [0]])))
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        if b - a > 1:
            yield x[a:b], y[a:b]
