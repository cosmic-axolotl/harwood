"""bplot -- onedspec's bplot.cl: splot run on each aperture of a list of spectra, its keys
from cursor files and its questions answered beforehand, each graph a page."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from . import icfitsession, ranges, shdr, splot
from .graph import Graph

#: gcurval.dat, what bplot reads when it is given no cursor file: q.
QUIT = "0 0 1 q\n"


@dataclass
class Plotted:
    """One spectrum gone through splot."""

    image: str
    aperture: int
    session: splot.Splot
    unanswered: str = ""        #: the question splot asked that has no answer
    pages: list[Graph] = field(default_factory=list)


def apertures(image: str, wanted: str, dispaxis: int, nsum: tuple[int, int]) -> list[int]:
    """slist's apertures of an image, opened as splot opens it: those `wanted` (ranges), or
    all; of a long slit, its lines."""
    chosen = ranges.parse(wanted, -ranges.RNG_MAXINT, ranges.RNG_MAXINT)
    smw = splot.open_image(splot.section_of(image)[0], dispaxis, nsum).smw
    found = range(1, smw.nspec + 1) if smw.format == shdr.ND else smw.aps
    return [int(a) for a in found if a in chosen]


def run(spectra: list[tuple[str, int]], cursors: list[str], params: dict,
        given: dict[str, str]) -> Iterator[Plotted]:
    """splot on each (image, aperture), the cursor files taken in turn and begun again when
    they end. {image} and {ap} in the new image's name are the spectrum's.

    Two things pass from one spectrum to the next, as in IRAF, whose splot stays in memory
    between the script's calls: the last key logged, so that the columns' names are written
    again only when it changes, and the errors' random deviates."""
    from pathlib import Path

    before = None
    for n, (image, aperture) in enumerate(spectra):
        stem = Path(splot.section_of(image)[0]).stem
        answers = dict(given)
        if "new_image" in answers:
            answers["new_image"] = answers["new_image"].replace("{image}", stem).replace(
                "{ap}", str(aperture))
        session = splot.Splot({**params, "line": aperture}, given=answers)
        if before is not None:
            session.key1, session.gasdev = before.key1, before.gasdev
        before = session
        done = Plotted(image, aperture, session)
        try:
            session.run([image], splot.cursor_reads(cursors[n % len(cursors)] if cursors
                                                    else QUIT))
        except EOFError as question:
            done.unanswered = str(question)
        done.pages = [page(frame) for frame in session.graphs]
        yield done


def _steps(x, y) -> tuple[np.ndarray, np.ndarray]:
    """gt_plot's histogram: a level at each point, halfway to its neighbours."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 2:
        return x, y
    middle = (x[1:] + x[:-1]) / 2
    edges = np.r_[2 * x[0] - middle[0], middle, 2 * x[-1] - middle[-1]]
    return np.repeat(edges, 2)[1:-1], np.repeat(y, 2)


def page(frame: dict) -> Graph:
    """One of splot's graphs, with what its keys drew over it."""
    if frame.get("graph") is not None:
        return icfitsession.page(frame["graph"])
    graph = Graph(frame["title"], frame["xlabel"], frame.get("ylabel", ""))
    graph.window = tuple(float(v) for v in frame["window"])
    for k, (x, y) in enumerate(frame["curves"]):
        if frame.get("histogram"):
            x, y = _steps(x, y)
        graph.line(x, y, ltype=1 if k == 0 else 2)
    height = graph.window[3] - graph.window[2]
    for kind, what, *style in frame.get("drawn", ()):
        ltype = style[0] if style else 1
        if kind == "line":
            x1, y1, x2, y2 = (float(v) for v in what)
            graph.line([x1, x2], [y1, y2], ltype=ltype, color=2)
        elif kind == "curve":
            graph.line(*what, ltype=ltype, color=2)
        elif kind == "polyline" and what:
            graph.line(*zip(*what, strict=True), ltype=ltype, color=2)
        elif kind == "vline":
            x, y = (float(v) for v in what)
            graph.line([x, x], [y, y + 0.04 * height], color=2)
        elif kind == "box":
            x1, y1, x2, y2 = (float(v) for v in what)
            graph.line([x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1], color=2)
        elif kind in ("label", "mabove", "mbelow"):
            x, y, text = float(what[0]), float(what[1]), str(what[2])
            up = {"label": 0, "mabove": 1, "mbelow": -1}[kind]
            if up:
                graph.line([x, x], [y + up * 0.02 * height, y + up * 0.05 * height], color=2)
            # over a line at the top of the graph it would be off the page
            y = min(max(y + up * 0.07 * height, graph.window[2] + 0.04 * height),
                    graph.window[3] - 0.04 * height) if height > 0 else y
            graph.text(x, y, text)
    return graph
