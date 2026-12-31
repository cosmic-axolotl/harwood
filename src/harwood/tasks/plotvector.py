"""IRAF's plot package, the tasks that draw one vector, and velvect.

pcol, pcols, prow, prows, pvector, phistogram and pradprof are core/plotvector.py's, and
velvect core/velvect.py's. From iraf-community 2.18, pkg/plot; see LICENSES/IRAF-COPYRIGHT.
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
    "mean": "One column has the noise of one pixel at each line. The mean of n has the root "
            "of n less, as long as what is looked at is the same in all of them.",
    "vector": "A line at any angle does not go through the centres of the pixels: each point "
              "is worked out from the four around it, and with --width it is the mean of as "
              "many, across the line.",
    "bins": "How many pixels have each value. A bin with one more whole number in it than the "
            "next would look like a tooth, so in an image of integers each has the same.",
    "centre": "The sums along the box's lines and columns, above their mean, have their "
              "centroid at the star.",
    "radial": "Every pixel at its own distance from the centre: a round star is one narrow "
              "curve, and what makes it wide is noise, a neighbour or a star that is not "
              "round.",
    "arrows": "The longest arrow is as long as the distance between two pixels, so that no "
              "arrow reaches past the next. The key under the frame says how much it is.",
    "draw": "The axes go around the data, unless they are given.",
}
_DEVICE = ("stdgraph: the window when there is a screen, else an SVG in this run's directory; "
           "a name ending in .svg writes it there.")
_APPEND = "Draw over the last graph, in its axes."


class _Axes(TaskParams):
    """What all the graphs with axes have."""

    title: str = Field("imtitle", description="Title; imtitle makes one of the image's name.")
    ylabel: str = Field("", description="Label of the y axis.")
    logx: bool = Field(False, description="Logarithmic x axis.")
    logy: bool = Field(False, description="Logarithmic y axis.")
    majrx: int = Field(5, description="Large divisions of x; under 3, no ticks.")
    minrx: int = Field(5, description="Small divisions of x, in IRAF's graph.")
    majry: int = Field(5, description="Large divisions of y; under 3, no ticks.")
    minry: int = Field(5, description="Small divisions of y, in IRAF's graph.")
    round: bool = Field(False, description="Take the axes out to the next large division.")
    fill: bool = Field(True, description="Fill the graph; no makes it square, in IRAF's.")
    append: bool = Field(False, description=_APPEND)
    device: str = Field("stdgraph", description=_DEVICE)


class _LineAxes(_Axes):
    wx1: float = Field(0.0, description="Left of the graph; the same as --wx2, the data's.")
    wx2: float = Field(0.0, description="Right of the graph.")
    wy1: float = Field(0.0, description="Bottom of the graph; the same as --wy2, the data's.")
    wy2: float = Field(0.0, description="Top of the graph.")
    pointmode: bool = Field(False, description="Draw marks, and not a line.")
    marker: str = Field("box", description="With --pointmode the mark: point box plus cross "
                                           "circle hebar vebar hline vline diamond. Without "
                                           "it the line: line, lhist or bhist, any other a "
                                           "line.")
    szmarker: float = Field(5e-3, description="Size of the marks: a part of the graph, or in "
                                              "units of the axes if negative.")
    vx1: float = Field(0.0, description="Left of the graph on IRAF's page, from 0 to 1.")
    vx2: float = Field(0.0, description="Right of the graph on the page.")
    vy1: float = Field(0.0, description="Bottom of the graph on the page.")
    vy2: float = Field(0.0, description="Top of the graph on the page.")


class _SectionAxes(_LineAxes):
    wcs: Literal["logical", "physical", "world"] = Field(
        "logical", description="Coordinates of the x axis: pixels of the image or section, of "
                               "the image it was cut from, or the header's.")
    xlabel: str = Field("wcslabel", description="Label of the x axis; wcslabel is the "
                                                "coordinates' own.")
    xformat: str = Field("wcsformat", description="IRAF format of the x axis's numbers, as "
                                                  "%.1f; wcsformat is the coordinates' own.")


def _onto(params):
    """The last graph, to draw over."""
    from ..core import graph as graphmod

    if not params.append:
        return None
    last = graphmod.last()
    if last is None:
        advice.fail("there is no graph to draw over", "draw one first, without --append")
    return last


def _shown(plot, params, what: str, stem: str, task: str, last=None) -> list[Path]:
    """The strokes in a new graph, or in the last one, and where it went."""
    from ..core import graph as graphmod
    from ..core import plotgraph
    from .imutil import _plot

    g = last
    if g is None:
        g = graphmod.Graph(plot.title_lines if plot.box else [], plot.xlabel, plot.ylabel,
                           logx=plot.xtran != "linear", logy=plot.ytran != "linear")
        g.xtran, g.ytran = plot.xtran, plot.ytran
        x1, x2, _ = plotgraph.fp_nondegenr(*plot.window[:2])
        y1, y2, _ = plotgraph.fp_nondegenr(*plot.window[2:])
        g.window = (float(x1), float(x2), float(y1), float(y2))
        g.square = plot.aspect
        g.frame = plot.box
    for s in plot.strokes:
        if s.kind == "line":
            g.line(s.x, s.y, s.ltype, s.color)
        elif s.kind == "points":
            for x, y in zip(s.x, s.y, strict=True):
                g.mark(x, y, "point", color=s.color)
        else:
            g.mark(s.x[0], s.y[0], s.kind, s.xsize, s.ysize, s.color)
    where = _plot(g, params.device, f"{task} · {what}", f"{stem}.{task}.svg", task=task)
    return [where] if where else []


def _points(x, y) -> list[dict]:
    return [{"x": float(a), "y": float(b)} for a, b in zip(x, y, strict=True)]


def _said(plot) -> list:
    return [advice.warn(line, "marks are point box plus cross circle hebar vebar hline vline "
                              "diamond") for line in plot.err.splitlines()]


def _stem(name: str) -> str:
    return Path(name.split("[")[0]).stem or "plot"


# ------------------------------------------------------------- pcol, pcols, prow, prows

class PcolParams(_SectionAxes):
    image: str = Field(..., description="An image, or a section of two dimensions.",
                       json_schema_extra={"positional": True})
    col: int = Field(..., ge=1, description="The column.",
                     json_schema_extra={"positional": True})


class PcolsParams(_SectionAxes):
    image: str = Field(..., description="An image, or a section of two dimensions.",
                       json_schema_extra={"positional": True})
    col1: int = Field(..., ge=1, description="The first column.",
                      json_schema_extra={"positional": True})
    col2: int = Field(..., ge=1, description="The last one.",
                      json_schema_extra={"positional": True})


class ProwParams(_SectionAxes):
    image: str = Field(..., description="An image, or a section of two dimensions.",
                       json_schema_extra={"positional": True})
    row: int = Field(..., ge=1, description="The row.", json_schema_extra={"positional": True})


class ProwsParams(_SectionAxes):
    image: str = Field(..., description="An image, or a section of two dimensions.",
                       json_schema_extra={"positional": True})
    row1: int = Field(..., ge=1, description="The first row.",
                      json_schema_extra={"positional": True})
    row2: int = Field(..., ge=1, description="The last one.",
                      json_schema_extra={"positional": True})


class _Section(Task):
    """The four of them: `what` is column or row."""

    package = "plot"
    what = "column"

    def _range(self, params) -> tuple[int, int]:
        first, last = {"pcol": ("col", "col"), "pcols": ("col1", "col2"),
                       "prow": ("row", "row"), "prows": ("row1", "row2")}[self.name]
        return getattr(params, first), getattr(params, last)

    def _name(self, params) -> str:
        first, last = self._range(params)
        return (f"{self.what}s {first} to {last}" if self.name.endswith("s")
                else f"{self.what} {first}")

    def plan(self, params) -> list[Step]:
        return [Step("average", f"{self._name(params)} of {params.image}", why=WHY["mean"]),
                Step("draw", params.device, why=WHY["draw"])]

    def execute(self, params) -> TaskResult:
        from ..core import plotvector

        last = _onto(params)
        data, header, axes = plotvector.open2d(params.image)
        if data.ndim != 2:
            advice.fail(f"{params.image} has {data.ndim} axes",
                        "give a plane of a cube, as 'cube.fits[*,*,1]'; for a spectrum there "
                        "is harwood graph")
        first, end = self._range(params)
        size = data.shape[1 if self.what == "column" else 0]
        if max(first, end) > size:
            if self.what == "column":
                advice.fail(f"column {max(first, end)} is outside {params.image}",
                            f"give one from 1 to {size}")
            advice.fail(f"row {max(first, end)} is outside {params.image}",
                        f"give one from 1 to {size}")
        x, y, label, xformat = plotvector.average(
            data, header, axes, 2 if self.what == "column" else 1, first, end, params.wcs)
        plot = plotvector.section(x, y, params.model_dump(), params.image,
                                  self._name(params), label, xformat, _window(last))
        outputs = _shown(plot, params, params.image, _stem(params.image), self.name, last)
        return TaskResult(data={"points": _points(x, y), "window": list(plot.window)},
                          outputs=outputs, steps=self.plan(params), warnings=_said(plot))


def _window(last):
    return None if last is None else last.window


@register
class Pcol(_Section):
    """IRAF's pcol, pkg/plot/t_pcol.x."""

    name = "pcol"
    description = "Plot a column of an image."
    Params = PcolParams


@register
class Pcols(_Section):
    """IRAF's pcols, pkg/plot/t_pcols.x."""

    name = "pcols"
    description = "Plot the mean of some columns of an image."
    Params = PcolsParams


@register
class Prow(_Section):
    """IRAF's prow, pkg/plot/t_prow.x."""

    name = "prow"
    what = "row"
    description = "Plot a row of an image."
    Params = ProwParams


@register
class Prows(_Section):
    """IRAF's prows, pkg/plot/t_prows.x."""

    name = "prows"
    what = "row"
    description = "Plot the mean of some rows of an image."
    Params = ProwsParams


# ------------------------------------------------------------- pvector

class PvectorParams(_LineAxes):
    image: str = Field(..., description="An image of one or two dimensions.",
                       json_schema_extra={"positional": True})
    x1: float | None = Field(None, description="x of the first point.",
                             json_schema_extra={"positional": True})
    y1: float | None = Field(None, description="y of the first point.",
                             json_schema_extra={"positional": True})
    x2: float | None = Field(None, description="x of the last point.",
                             json_schema_extra={"positional": True})
    y2: float | None = Field(None, description="y of the last point.",
                             json_schema_extra={"positional": True})
    theta: float | None = Field(None, ge=0, le=360, description="Angle of the vector, from x "
                                                                "towards y, in place of the "
                                                                "points.")
    xc: float | None = Field(None, description="With --theta, x of its centre; empty is the "
                                               "image's.")
    yc: float | None = Field(None, description="With --theta, y of its centre.")
    length: float | None = Field(None, gt=0, description="With --theta, its length in pixels; "
                                                         "empty goes to the edges.")
    width: int = Field(1, ge=1, description="Pixels across the vector to take the mean of.")
    boundary: Literal["constant", "nearest", "reflect", "wrap", "project"] = Field(
        "constant", description="What there is past the edges, for a wide vector.")
    constant: float = Field(0.0, description="The value there, with constant.")
    vec_output: str = Field("", description="Write the vector here, and draw nothing: a file, "
                                            "or STDOUT.")
    out_type: Literal["text", "image"] = Field("text", description="What to write there.")
    xlabel: str = Field("", description="Label of the x axis.")


@register
class Pvector(Task[PvectorParams]):
    """IRAF's pvector, pkg/plot/t_pvector.x."""

    name = "pvector"
    package = "plot"
    description = "Plot an image along a line at any angle."
    Params = PvectorParams

    def plan(self, params: PvectorParams) -> list[Step]:
        what = (f"({params.x1:g}, {params.y1:g}) to ({params.x2:g}, {params.y2:g})"
                if params.theta is None and None not in self._ends(params)
                else f"at {params.theta} degrees")
        return [Step("sample", f"{params.image}, {what}, {params.width} wide",
                     why=WHY["vector"]),
                Step("write", params.vec_output) if params.vec_output.strip()
                else Step("draw", params.device, why=WHY["draw"])]

    @staticmethod
    def _ends(params):
        return params.x1, params.y1, params.x2, params.y2

    def execute(self, params: PvectorParams) -> TaskResult:
        import numpy as np

        from ..core import images, plotvector

        last = _onto(params)
        data, header = images.read(params.image)
        data = np.asarray(data)
        if data.ndim > 2:
            advice.fail(f"{params.image} has {data.ndim} axes",
                        "give a plane of it, as 'cube.fits[*,*,1]'")
        nx, ny = data.shape[-1], (data.shape[0] if data.ndim == 2 else 1)
        if params.theta is not None:
            ends = plotvector.bounds((nx + 1) / 2 if params.xc is None else params.xc,
                                     (ny + 1) / 2 if params.yc is None else params.yc,
                                     params.length, params.theta, nx, ny)
        elif None in self._ends(params):
            advice.fail("the vector has no ends", "give x1 y1 x2 y2 after the image, or "
                                                  "--theta")
        else:
            ends = self._ends(params)
        x, y, ends = plotvector.sampled(data, *ends, params.width, params.boundary,
                                        params.constant)
        steps = self.plan(params)
        result = {"points": _points(x, y), "ends": [float(v) for v in ends]}
        target = params.vec_output.strip()
        if target:
            lines, outputs = self._write(params, target, x, y, ends, header)
            return TaskResult(data=result, stdout=lines, outputs=outputs, steps=steps)
        plot = plotvector.vector(x, y, params.model_dump(), params.image, ends, params.width,
                                 _window(last))
        outputs = _shown(plot, params, params.image, _stem(params.image), "pvector", last)
        return TaskResult(data={**result, "window": list(plot.window)}, outputs=outputs,
                          steps=steps, warnings=_said(plot))

    @staticmethod
    def _write(params, target: str, x, y, ends, header):
        import re

        import numpy as np
        from astropy.io import fits

        from ..core import plotvector
        from ..core.iraffmt import printf

        if params.out_type == "text":
            lines = [f"{printf(float(a), 'f', 1)}  {printf(float(b), 'f', 4)}"
                     for a, b in zip(x, y, strict=True)]
            if target.upper() == "STDOUT":
                return lines, []
            with open(target, "a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
            return None, [Path(target)]
        path = Path(target if target.endswith((".fits", ".fit", ".fts")) else target + ".fits")
        if target.upper() == "STDOUT":
            advice.fail("an image does not go to STDOUT", "give the name of a file")
        if path.exists():
            advice.fail(f"{path} already exists", "give another name, or remove it",
                        FileExistsError)
        # The coordinates of the image it came from are not those of a line across it.
        cards = fits.Header(header, copy=True) if header is not None else fits.Header()
        old = re.compile(r"(CTYPE|CRVAL|CRPIX|CDELT|CUNIT|CROTA)\d$|(CD|PC|LTM|PV)\d_\d+$|"
                         r"LTV\d$|WAT\d_\d+$|WCSDIM$|BZERO$|BSCALE$|NAXIS\d*$|BITPIX$|"
                         r"SIMPLE$|XTENSION$|EXTEND$|EXTNAME$|EXTVER$|PCOUNT$|GCOUNT$")
        for key in [k for k in cards if old.match(k)]:
            cards.remove(key, ignore_missing=True, remove_all=True)
        where, width = plotvector.between(ends, params.width)
        cards["VSLICE"] = f"{params.image}: vector {where}  {width}"
        fits.writeto(path, np.asarray(y, np.float32), cards)
        return None, [path]


# ------------------------------------------------------------- phistogram

class _BoxAxes(_Axes):
    wx1: float | None = Field(None, description="Left of the graph; empty is the data's.")
    wx2: float | None = Field(None, description="Right of the graph; empty is the data's.")
    wy2: float | None = Field(None, description="Top of the graph; empty is the data's.")
    box: bool = Field(True, description="Draw the axes and the title.")
    ticklabels: bool = Field(True, description="Number the divisions, in IRAF's graph.")
    vx1: float = Field(0.0, description="Left of the graph on IRAF's page, from 0 to 1.")
    vx2: float = Field(1.0, description="Right of the graph on the page.")
    vy1: float = Field(0.0, description="Bottom of the graph on the page.")
    vy2: float = Field(1.0, description="Top of the graph on the page.")


class PhistogramParams(_BoxAxes):
    input: str = Field(..., description="An image or a section, or a file with a number at "
                                        "the beginning of each line; STDIN reads them from "
                                        "the standard input.",
                       json_schema_extra={"positional": True})
    z1: float | None = Field(None, description="Lowest value; empty is the data's.")
    z2: float | None = Field(None, description="Highest value; empty is the data's.")
    binwidth: float | None = Field(None, gt=0, description="Width of a bin; empty goes by "
                                                           "--nbins.")
    nbins: int = Field(512, ge=1, description="How many bins.")
    autoscale: bool = Field(True, description="In an image of integers, change --nbins and "
                                              "--z2 so that all bins have as many values.")
    top_closed: bool = Field(False, description="Count what is equal to --z2 in the last bin.")
    hist_type: Literal["normal", "cumulative", "difference", "second_difference"] = Field(
        "normal", description="What to show: the counts, their sum so far, or the difference "
                              "from each bin to the next, once or twice.")
    listout: bool = Field(False, description="List it, and draw nothing.")
    xlabel: str = Field("Data values", description="Label of the x axis.")
    ylabel: str = Field("Counts", description="Label of the y axis.")
    wy1: float | None = Field(0.0, description="Bottom of the graph.")
    logy: bool = Field(True, description="Logarithmic y axis.")
    plot_type: Literal["line", "box", "fullbox"] = Field(
        "line", description="A line through the middle of the bins, their outline, or each "
                            "bin whole.")
    pattern: Literal["solid", "dashed", "dotted", "dotdash"] = Field(
        "solid", description="The line's pattern, to tell one over another.")


@register
class Phistogram(Task[PhistogramParams]):
    """IRAF's phistogram, pkg/plot/phistogram.x."""

    name = "phistogram"
    package = "plot"
    description = "Plot or list the histogram of an image or of a list."
    Params = PhistogramParams

    def plan(self, params: PhistogramParams) -> list[Step]:
        bins = (f"{params.nbins} bins" if params.binwidth is None
                else f"bins of {params.binwidth:g}")
        return [Step("count", f"{params.input}, {bins}", why=WHY["bins"]),
                Step("list", "standard output") if params.listout
                else Step("draw", params.device, why=WHY["draw"])]

    def execute(self, params: PhistogramParams) -> TaskResult:
        import numpy as np

        from ..core import examine, images, plotgraph, plotvector

        last = None if params.listout else _onto(params)
        name, about, integer = params.input.strip(), "", False
        if name in ("-", "STDIN"):
            values = plotvector.read_values(sys.stdin.read().splitlines())
        elif plotgraph.is_list(name):
            values = plotvector.read_values(
                Path(name).read_text(encoding="utf-8", errors="replace").splitlines())
        else:
            data, header = images.read(name)
            values = np.asarray(data).ravel()
            integer = examine.native(data, header) is not data
            about = str(header.get("OBJECT", "")).strip() if header is not None else ""
        values = values[np.isfinite(values)]
        if not values.size:
            advice.fail(f"{name} has no numbers",
                        "a list has one at the beginning of each line")
        h = plotvector.Histogram(values, integer, params.z1, params.z2, params.binwidth,
                                 params.nbins, params.autoscale, params.top_closed,
                                 params.hist_type)
        if h.flat:
            return TaskResult(steps=self.plan(params), warnings=[advice.warn(
                f"{name} has no data range", "all its values are the same: there is nothing "
                                             "to show")])
        if not h.nbins:
            advice.fail("one bin has no difference", "give more --nbins")
        found = {"z1": float(h.z1), "z2": float(h.z2), "width": float(h.dz),
                 "bins": [{"value": float(z), "count": int(n)}
                          for z, n in zip(h.centres, h.counts, strict=True)]}
        if params.listout:
            return TaskResult(data=found, stdout=h.listed(), steps=self.plan(params))
        plot = plotvector.histogram(h, params.model_dump(), name, about, _window(last))
        warnings = []
        lowest = int(min(h.counts))
        if lowest < 0 and params.wy1 is not None and params.wy1 >= 0:
            warnings.append(advice.warn(
                "the differences under zero are out of the graph",
                f"give --wy1 {lowest} to see them all"))
        outputs = _shown(plot, params, name, _stem(name), "phistogram", last)
        return TaskResult(data={**found, "window": list(plot.window)}, outputs=outputs,
                          steps=self.plan(params), warnings=warnings)


# ------------------------------------------------------------- pradprof

#: pradprof has a parameter called list, which hides the type's name in its class.
_Images = list[str]


class PradprofParams(_BoxAxes):
    input: _Images = Field(..., description="Images with the star at the same place.",
                             json_schema_extra={"positional": True})
    xinit: float = Field(..., description="x of the star, about.",
                         json_schema_extra={"positional": True})
    yinit: float = Field(..., description="y of the star, about.",
                         json_schema_extra={"positional": True})
    radius: float = Field(11.0, ge=1.5, description="How far to go, in pixels.")
    az1: float = Field(0.0, description="Only from this azimuth, in degrees from x towards y.")
    az2: float = Field(360.0, description="To this one.")
    center: bool = Field(True, description="Find the star's centre; no takes the place given.")
    cboxsize: int = Field(5, ge=3, description="Box to find it in, in pixels; an even one is "
                                               "made one more.")
    list: bool = Field(False, description="List the pixels, and draw nothing.")
    xlabel: str = Field("Radius", description="Label of the x axis.")
    ylabel: str = Field("Intensity", description="Label of the y axis.")
    wy1: float | None = Field(None, description="Bottom of the graph; empty is the data's.")
    pointmode: bool = Field(True, description="Draw marks; no draws a line from pixel to "
                                              "pixel, in the order of the image.")
    marker: str = Field("plus", description="The mark: point box plus cross circle hebar "
                                            "vebar hline vline diamond.")
    szmarker: float = Field(1.0, description="Its size: from 1 to 4, or under 1 a part of the "
                                             "graph.")


@register
class Pradprof(Task[PradprofParams]):
    """IRAF's pradprof, pkg/plot/t_pradprof.x."""

    name = "pradprof"
    package = "plot"
    description = "Plot or list the radial profile of a star."
    Params = PradprofParams

    def plan(self, params: PradprofParams) -> list[Step]:
        steps = []
        if params.center:
            steps.append(Step("centre", f"about ({params.xinit:g}, {params.yinit:g})",
                              why=WHY["centre"]))
        return [*steps, Step("profile", f"{params.radius:g} pixels", why=WHY["radial"]),
                Step("list", "standard output") if params.list
                else Step("draw", params.device, why=WHY["draw"])]

    def execute(self, params: PradprofParams) -> TaskResult:
        import numpy as np

        from ..core import images, plotvector

        last = None if params.list else _onto(params)
        lines, outputs, rows, profile = [], [], [], []
        box = params.cboxsize + (params.cboxsize % 2 == 0)
        specs = images.expand(params.input)
        for spec in specs:
            data, _ = images.read(spec)
            data = np.asarray(data)
            if data.ndim != 2:
                advice.fail(f"{spec} has {data.ndim} axes",
                            "give a plane of it, as 'cube.fits[*,*,1]'")
            xc, yc = params.xinit, params.yinit
            if params.center:
                xc, yc = plotvector.centre(data, xc, yc, box)
            r, value = plotvector.radial(data, xc, yc, params.radius, params.az1, params.az2)
            if not r.size:
                advice.fail(f"{spec} has no pixel between those azimuths",
                            "give --az1 and --az2 further apart")
            rows.append({"image": str(spec), "x": float(xc), "y": float(yc),
                         "pixels": len(r)})
            profile += [{"image": str(spec), "radius": float(a), "value": float(b)}
                        for a, b in zip(r, value, strict=True)]
            if params.list:
                lines += plotvector.radial_list(str(spec), xc, yc, params.az1, params.az2, r,
                                                value)
                continue
            plot = plotvector.radial_plot(r, value, params.model_dump(), str(spec), xc, yc)
            outputs += _shown(plot, params, str(spec), _stem(str(spec)), "pradprof", last)
        return TaskResult(data={"rows": rows, "profile": profile}, outputs=outputs,
                          steps=self.plan(params), stdout=lines if params.list else None)


# ------------------------------------------------------------- velvect

class VelvectParams(TaskParams):
    u_image: str = Field(..., description="Image or section with the part along x.",
                         json_schema_extra={"positional": True})
    v_image: str = Field(..., description="Another of the same size, with the part along y.",
                         json_schema_extra={"positional": True})
    title: str = Field("imtitle", description="Title; imtitle is the first image's name and "
                                              "title.")
    append: bool = Field(False, description=_APPEND)
    verbose: bool = Field(True, description="Warn that a large image has too many arrows.")
    device: str = Field("stdgraph", description=_DEVICE)


@register
class Velvect(Task[VelvectParams]):
    """IRAF's velvect: pkg/plot/t_velvect.x and NCAR's VELVCT."""

    name = "velvect"
    package = "plot"
    description = "Plot a field of vectors, from two images, as arrows."
    Params = VelvectParams

    def plan(self, params: VelvectParams) -> list[Step]:
        return [Step("draw", f"{params.u_image}, {params.v_image}", why=WHY["arrows"])]

    def execute(self, params: VelvectParams) -> TaskResult:
        import numpy as np

        from ..core import graph as graphmod
        from ..core import images, velvect
        from .imutil import _plot

        last = _onto(params)
        u, header = images.read(params.u_image)
        v, _ = images.read(params.v_image)
        for name, data in ((params.u_image, u), (params.v_image, v)):
            if data.ndim != 2 or min(data.shape) < 2:
                advice.fail(f"{name} is not of two dimensions", "give a section that is, as "
                                                                "'cube.fits[*,*,1]'")
        if u.shape != v.shape:
            advice.fail("U and V subrasters must be same size",
                        "give the same section of both")
        if not (np.isfinite(u).all() and np.isfinite(v).all()):
            advice.fail("there are pixels that are not numbers",
                        "put a number there first, with harwood imreplace")
        warnings = []
        if params.verbose and u.size > 128 ** 2:
            warnings.append(advice.warn(
                f"{u.shape[1]} x {u.shape[0]} arrows are too many to be seen",
                "give one in some, as 'u.fits[*:8,*:8]' and 'v.fits[*:8,*:8]'"))
        d = velvect.velvect(u, v)
        lines = [np.asarray(line, float) / 32767 for line in d.lines]
        g = last
        if g is None:
            title = params.title
            if title == "imtitle":
                title = f"{params.u_image}: {str(header.get('OBJECT', '')).strip()}"
            g = graphmod.Graph([title])
            g.frame, g.lock_aspect, g.window = False, True, (0.0, 1.0, 0.0, 1.0)
            # NCAR has the number over the arrow of the key and its words under it, one on the
            # other in a page this small: here they are in a line before it.
            words = " ".join(t[2].strip() for t in reversed(d.texts))
            if d.length:
                g.label(28400 / 32767, 608 / 32767, words, anchor=(1.0, 0.5))
            else:
                g.label(0.5, 0.5, words)
        elif g.frame:
            lines = d.on_pixels(*u.shape[::-1])         # the other graph has the axes
        if lines:
            gap = np.full((1, 2), np.nan)
            points = np.concatenate([part for line in lines for part in (line, gap)])
            g.line(points[:, 0], points[:, 1])
        where = _plot(g, params.device, f"velvect · {params.u_image}",
                      _stem(params.u_image) + ".velvect.svg", task="velvect")
        return TaskResult(data={"largest": d.largest}, steps=self.plan(params),
                          warnings=warnings, outputs=[where] if where else [])
