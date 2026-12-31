"""plot -- IRAF's plot package: graph.

graph draws lists of y or of x,y (files, or what comes on standard input) and
image sections reduced to a vector, up to twenty curves on one pair of axes. The
reading, the window, the line types and colours, the marks and the histogram
steps are core/plotgraph.py, a port of IRAF's; the curves are drawn in the window,
or into an SVG file without a screen.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult

WHY = {
    "read": "Each operand as IRAF's graph takes it: a text file is a list (y alone, "
            "or x y), anything else an image whose section is averaged onto one axis.",
    "window": "The data's extent, or the window given; with the box, glabax's "
              "adjustments: no zero width, elog where a log axis reaches zero, and "
              "out to the next major tick with round (always on a log axis).",
    "draw": "Lines, histogram steps or marks, in the line types and colours of the "
            "lists, as GIO draws them.",
}


class GraphParams(TaskParams):
    input: list[str] = Field(
        default_factory=list,
        description="Lists (text files: y, or x y, a line each) and images or image "
                    "sections, overplotted. Empty, '-' or STDIN: read the list from "
                    "standard input (`... | harwood graph`).",
        json_schema_extra={"positional": True})
    wx1: float = Field(0.0, description="Left world x; wx1 = wx2 autoscales.")
    wx2: float = Field(0.0, description="Right world x.")
    wy1: float = Field(0.0, description="Lower world y; wy1 = wy2 autoscales.")
    wy2: float = Field(0.0, description="Upper world y.")
    wcs: Literal["logical", "physical", "world"] = Field(
        "logical", description="Coordinates of an image's axis.")
    axis: int = Field(1, ge=1, le=7, description="Image axis the projection is onto "
                                                 "(the mean over the others).")
    transpose: bool = Field(False, description="Swap x and y.")
    pointmode: bool = Field(False, description="Plot marks instead of lines.")
    marker: str = Field("box", description="Mark (point box plus cross circle hebar "
                                           "vebar hline vline diamond), or without "
                                           "pointmode the line: line, lhist, bhist.")
    szmarker: float = Field(5e-3, description="Mark size in NDC; 0 or less: read from "
                                              "a third column (negative scales it).")
    ltypes: str = Field("", description="Line types of the curves, 1-4 (solid, dashed, "
                                        "dotted, dot-dashed). Empty: one each.")
    colors: str = Field("", description="Colours of the curves, 1-9. Empty: one each.")
    logx: bool = Field(False, description="Log x axis.")
    logy: bool = Field(False, description="Log y axis.")
    box: bool = Field(True, description="Draw the axes, the labels and the title.")
    ticklabels: bool = Field(True, description="Label the ticks.")
    xlabel: str = Field("wcslabel", description="X label; wcslabel: the image's.")
    ylabel: str = Field("", description="Y label.")
    xformat: str = Field("wcsformat", description="X tick format; wcsformat: the image's.")
    yformat: str = Field("", description="Y tick format.")
    title: str = Field("imtitle", description="Title; imtitle: the first image's.")
    lintran: bool = Field(False, description="Map x from p1..p2 onto q1..q2.")
    p1: float = Field(0.0, description="lintran: start of the input range (p1 = p2 = 0: "
                                       "pixels 1 to n).")
    p2: float = Field(0.0, description="lintran: end of the input range.")
    q1: float = Field(0.0, description="lintran: start of the output range.")
    q2: float = Field(1.0, description="lintran: end of the output range.")
    vx1: float = Field(0.0, description="Viewport, NDC (IRAF's device; the window "
                                        "here fills its panel).")
    vx2: float = Field(0.0, description="Viewport right.")
    vy1: float = Field(0.0, description="Viewport bottom.")
    vy2: float = Field(0.0, description="Viewport top.")
    majrx: int = Field(5, description="Major divisions on x (fewer than 3: no ticks, "
                                      "no rounding).")
    minrx: int = Field(5, description="Minor divisions on x.")
    majry: int = Field(5, description="Major divisions on y.")
    minry: int = Field(5, description="Minor divisions on y.")
    overplot: bool = Field(False, description="IRAF's overplot on the device: refused, "
                                              "give all the curves to one graph.")
    append: bool = Field(False, description="Draw over the last graph, in its axes.")
    device: str = Field("stdgraph", description="stdgraph: the window when there is a "
                                                "screen, else an SVG in this run's "
                                                "directory; a name ending in .svg "
                                                "writes there.")
    round: bool = Field(False, description="Round the window out to major ticks.")
    fill: bool = Field(True, description="Fill the viewport (no: unit aspect ratio, "
                                         "IRAF's device).")


def _fix(message: str) -> str:
    """What to do about each of graph's complaints."""
    if message.startswith("no args"):
        return ("the line has no number IRAF can read: a comment must begin in the "
                "first column with #")
    if message.startswith("only 1 arg"):
        return ("the list's first line has x and y, so every line needs both; a comma "
                "ends a number, separate them with spaces")
    if message.startswith("no szmark"):
        return "with szmarker 0 or less each line needs a third number, the mark's size"
    if message.startswith("Unrecognized marker"):
        return "markers are point box plus cross circle hebar vebar hline vline diamond"
    if "Cannot open" in message:
        return "a text file is a list and anything else an image: check the name"
    return "check the operand and the axis"


@register
class Graph(Task[GraphParams]):
    """IRAF's graph, pkg/plot/t_graph.x: lists and image projections, as IRAF 2.18
    reads them, with the window and every point drawn identical to IRAF's metacode
    on 77 cases."""

    name = "graph"
    package = "plot"
    description = "Graph lists (y, or x y) and image sections, overplotted."
    Params = GraphParams

    def plan(self, params: GraphParams) -> list[Step]:
        what = ", ".join(params.input) or "standard input"
        window = ("the data's" if params.wx1 == params.wx2 and params.wy1 == params.wy2
                  else f"{params.wx1:g}..{params.wx2:g}, {params.wy1:g}..{params.wy2:g}")
        return [Step("read", what, why=WHY["read"]),
                Step("window", window, why=WHY["window"]),
                Step("draw", f"marks ({params.marker})" if params.pointmode
                     else params.marker if params.marker in ("lhist", "bhist")
                     else "lines", why=WHY["draw"])]

    def execute(self, params: GraphParams) -> TaskResult:
        from ..core import graph as graphmod
        from ..core import plotgraph
        from .imutil import _plot

        values = params.model_dump()
        names = [n for n in params.input if n.strip()]
        stdin = None
        if not names or names in (["-"], ["STDIN"]):
            if sys.stdin is None or sys.stdin.isatty():
                advice.fail("graph has nothing to plot", "name lists or images, or "
                            "pipe a list in: `... | harwood graph`")
            stdin = sys.stdin.read()
        values["input"] = ",".join(names)
        last = onto = None
        if params.append:
            last = graphmod.last()
            if last is None:
                advice.fail("there is no graph to draw over",
                            "draw one first, without --append")
            onto = (last.window or last.axes_window(),
                    last.xtran or ("log" if last.logx else "linear"),
                    last.ytran or ("log" if last.logy else "linear"))
        try:
            plot = plotgraph.graph(values, stdin, onto)
        except plotgraph.GraphError as error:
            advice.fail(f"graph stopped: {error}", "check the names and the axis")
        warnings = [advice.warn(line.removeprefix("Warning: "), _fix(line))
                    for line in plot.err.splitlines() if line.strip()]

        g = last
        if g is None:
            g = graphmod.Graph(plot.title_lines if plot.box else [],
                               plot.xlabel, plot.ylabel, logy=plot.ytran != "linear",
                               logx=plot.xtran != "linear")
            g.xtran, g.ytran = plot.xtran, plot.ytran
            x1, x2, y1, y2 = plot.window
            x1, x2, _ = plotgraph.fp_nondegenr(x1, x2)
            y1, y2, _ = plotgraph.fp_nondegenr(y1, y2)
            g.window = (float(x1), float(x2), float(y1), float(y2))
        for s in plot.strokes:
            if s.kind == "line":
                g.line(s.x, s.y, s.ltype, s.color)
            elif s.kind == "points":
                for x, y in zip(s.x, s.y, strict=True):
                    g.mark(x, y, "point", color=s.color)
            else:
                g.mark(s.x[0], s.y[0], s.kind, s.xsize, s.ysize, s.color)
        first = names[0] if names else "STDIN"
        where = _plot(g, params.device, f"graph · {first}",
                      Path(first).stem.split("[")[0] + ".graph.svg", task="graph")
        data = {"curves": [{"points": int(len(c.x)), "ltype": c.ltype, "color": c.color}
                           for c in plot.curves],
                "window": [float(w) for w in (plot.window if last else g.window)],
                "xtran": plot.xtran, "ytran": plot.ytran}
        return TaskResult(data=data, steps=self.plan(params), warnings=warnings,
                          outputs=[where] if where else [])


# ------------------------------------------------------------- contour

CWHY = {
    "grid": "The image reduced to about xres by yres points, by block averaging (or "
            "subsampling), as IRAF's contour does; the aspect ratio kept with preserve.",
    "levels": "NCAR's CLGEN: from the floor (the minimum) to the ceiling (the maximum) "
              "by the interval, or a round step for about ncontours (16 by default); "
              "every fourth level labelled.",
    "draw": "The curves where the grid crosses each level, negative ones dashed; the "
            "perimeter in the image's pixels, the title and the levels' line under it.",
}


class ContourParams(TaskParams):
    image: str = Field(..., description="Image or image section.",
                       json_schema_extra={"positional": True})
    floor: float | None = Field(None, description="Lowest level (empty: the minimum).")
    ceiling: float | None = Field(None, description="Highest level (empty: the maximum).")
    zero: float = Field(0.0, description="Subtracted from the data and the levels.")
    ncontours: int = Field(0, description="About how many levels (0: by the interval, "
                                          "or 16).")
    interval: float = Field(0.0, description="Level step (0: a round one).")
    nhi: Literal[-1, 0, 1] = Field(-1, description="-1 nothing, 0 mark highs and lows, "
                                                  "1 the value at points of the grid.")
    dashpat: int = Field(528, description="Dash pattern of negative levels (bits).")
    title: str = Field("imtitle", description="Title; imtitle: the image's name and "
                                              "title.")
    preserve: bool = Field(True, description="Keep the aspect ratio when reducing.")
    label: bool = Field(True, description="Label the major levels.")
    fill: bool = Field(False, description="Fill the window instead of square pixels.")
    xres: int = Field(64, ge=0, description="Resolution in x (0: the image's).")
    yres: int = Field(64, ge=0, description="Resolution in y (0: the image's).")
    perimeter: bool = Field(True, description="Draw the labelled perimeter, the title "
                                              "and the levels' line.")
    subsample: bool = Field(False, description="Subsample instead of block average.")
    device: str = Field("stdgraph", description="stdgraph: the window when there is a "
                                                "screen, else an SVG; or a file.svg.")


@register
class Contour(Task[ContourParams]):
    """IRAF's contour (pkg/plot/t_contour.x): the grid, the levels, their labels, the
    high and low marks and the texts IRAF's (NCAR's CLGEN, REORD, ENCD, MINMAX), and
    the curves NCAR's (CONREC and DASHSMTH: traced, smoothed, dashed and labelled as
    IRAF draws them, every point of its metacode)."""

    name = "contour"
    package = "plot"
    description = "Contour map of an image."
    Params = ContourParams

    def plan(self, params: ContourParams) -> list[Step]:
        return [Step("grid", f"{params.image}, {params.xres}x{params.yres}",
                     why=CWHY["grid"]),
                Step("levels", f"{params.ncontours or 'about 16'} levels"
                     if not params.interval else f"every {params.interval:g}",
                     why=CWHY["levels"]),
                Step("draw", params.device, why=CWHY["draw"])]

    def execute(self, params: ContourParams) -> TaskResult:
        from ..core import contour as cmod
        from ..core import graph as graphmod
        from ..core import images
        from .imutil import _plot

        data, header = images.read(params.image)
        imtitle = str(header.get("OBJECT", "")).strip() if header is not None else ""
        try:
            m = cmod.contour(data, params.image, params.title, imtitle, params.floor,
                             params.ceiling, params.zero, params.ncontours,
                             params.interval, params.nhi, params.dashpat, params.label,
                             params.xres, params.yres, params.subsample, params.preserve,
                             params.perimeter, params.fill)
        except cmod.ContourError as error:
            advice.fail(f"contour: {error}", "give a floor and a ceiling the data cross")
        g = graphmod.Graph([m.title, m.caption] if params.perimeter else [],
                           "Column (pixels)" if params.perimeter else "",
                           "Line (pixels)" if params.perimeter else "")
        g.window = (1.0, float(m.ncols), 1.0, float(m.nlines))
        g.lock_aspect = not params.fill
        g.frame = params.perimeter
        # NCAR's dashes are breaks in its polylines: each piece is drawn solid
        for lev in m.levels:
            for curve in lev.curves:
                g.line(curve[:, 0], curve[:, 1], 1, 1)
        for x, y, text, angle, height in m.texts:
            g.label(x, y, text.strip(), angle=angle, size=height)
        where = _plot(g, params.device, f"contour · {params.image}",
                      images.parse(params.image).path.stem + ".contour.svg",
                      task="contour")
        text = [m.message.strip()] if m.message else []
        data_out = {"levels": [{"value": lev.value, "major": lev.major,
                                "label": lev.label.strip(), "curves": len(lev.curves)}
                               for lev in m.levels],
                    "floor": m.floor, "ceiling": m.ceiling, "interval": m.interval,
                    "caption": m.caption, "text": text}
        return TaskResult(data=data_out, steps=self.plan(params),
                          outputs=[where] if where else [])


# ------------------------------------------------------------- surface

SWHY = {
    "grid": "The image reduced to about xres by yres points (block averaged or "
            "subsampled), clipped to the floor and the ceiling.",
    "view": "EZSRFC's: the grid twice as wide as the data's range is high, the eye ten "
            "ranges away at angh (horizontal) and angv (vertical), TRN32S's perspective.",
    "hidden": "SRFACE's floating horizon: the lines drawn from the side nearest the eye, "
              "each only where it rises above, or falls below, all drawn before it -- "
              "what a ridge hides is not drawn.",
}


class SurfaceParams(TaskParams):
    image: str = Field(..., description="Image or image section.",
                       json_schema_extra={"positional": True})
    floor: float | None = Field(None, description="Lowest value plotted (empty: the "
                                                  "minimum); lower values are raised to it.")
    ceiling: float | None = Field(None, description="Highest value plotted (empty: the "
                                                    "maximum).")
    angh: float = Field(-33.0, description="Horizontal viewing angle, degrees.")
    angv: float = Field(25.0, description="Vertical viewing angle, degrees.")
    title: str = Field("imtitle", description="Title; imtitle: the image's name and "
                                              "title.")
    label: bool = Field(False, description="Label the axes along the base.")
    preserve: bool = Field(True, description="Keep the aspect ratio when reducing.")
    xres: int = Field(64, ge=0, description="Resolution in x (0: the image's).")
    yres: int = Field(64, ge=0, description="Resolution in y (0: the image's).")
    subsample: bool = Field(False, description="Subsample instead of block average.")
    device: str = Field("stdgraph", description="stdgraph: the window when there is a "
                                                "screen, else an SVG; or a file.svg.")


@register
class Surface(Task[SurfaceParams]):
    """IRAF's surface (pkg/plot/t_surface.x): the grid, the limits and their messages,
    and NCAR's drawing (EZSRFC, SRFACE's floating horizon, srf_perimeter and PWRZS's
    labels): every line IRAF puts into its metacode."""

    name = "surface"
    package = "plot"
    description = "Perspective view of an image as a surface."
    Params = SurfaceParams

    def plan(self, params: SurfaceParams) -> list[Step]:
        return [Step("grid", f"{params.image}, {params.xres}x{params.yres}",
                     why=SWHY["grid"]),
                Step("view", f"angh {params.angh:g}, angv {params.angv:g}",
                     why=SWHY["view"]),
                Step("hidden", params.device, why=SWHY["hidden"])]

    def execute(self, params: SurfaceParams) -> TaskResult:
        from ..core import graph as graphmod
        from ..core import images
        from ..core import surface as smod
        from .imutil import _plot

        data, header = images.read(params.image)
        imtitle = str(header.get("OBJECT", "")).strip() if header is not None else ""
        try:
            s = smod.surface(data, params.image, params.title, imtitle, params.floor,
                             params.ceiling, params.angh, params.angv, params.xres,
                             params.yres, params.subsample, params.preserve)
        except smod.SurfaceError as error:
            # IRAF prints it and draws nothing; it is not an error of the task
            return TaskResult(data={"text": [str(error)]}, steps=self.plan(params),
                              warnings=[advice.warn(str(error), "give a floor and a "
                                                    "ceiling the data cross")])
        g = graphmod.Graph([s.title])
        g.frame = False
        g.lock_aspect = True
        # NCAR's frame over the whole viewport, or (label) over 0.1..0.9 of it
        pad = 1023.0 / 8 if params.label else 0.0
        g.window = (1.0 - pad, 1024.0 + pad, 1.0 - pad, 1024.0 + pad)
        import numpy as np

        drawing = smod.draw(s, params.label)
        lo, hi = smod.viewport(params.label)[:2]
        # what IRAF draws, from GKI back to NCAR's frame; SRFACE draws a line it sees
        # from both its horizons twice, the picture once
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
        where = _plot(g, params.device, f"surface · {params.image}",
                      images.parse(params.image).path.stem + ".surface.svg",
                      task="surface")
        text = [line for line in s.message.splitlines() if line]
        return TaskResult(data={"text": text, "grid": list(s.z.shape[::-1])},
                          steps=self.plan(params), outputs=[where] if where else [])
