"""IRAF's obsutil package, the tasks that find a focus or measure a size: specfocus,
starfocus and psfmeasure.

From iraf-community 2.18, noao/obsutil/src/{specfocus,starfocus} (core/specfocus.py,
core/specfocusplot.py, core/psfmeasure.py and core/starfocusplot.py). See
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult
from .protools import _specs

WHY = {
    "sum": "Lines of the slit added up have less noise. Kept apart, they tell whether the "
           "focus is the same all along the slit.",
    "correlate": "A spectrum of narrow lines, multiplied by itself moved by some pixels, only "
                 "matches when it has not moved. The width of that peak, over the square root "
                 "of two, is that of the lines, all of them at once.",
    "shift": "Against the spectrum of the middle of the slit, the peak falls off centre by as "
             "much as the lines moved: the slit is not along the pixels.",
    "best": "A parabola through the narrowest and its neighbours has its bottom at the best "
            "focus, between the ones that were tried.",
    "mark": "Nothing is looked for: the stars are the ones pointed at. Bright, alone and not "
            "saturated ones measure the telescope; the others measure themselves.",
    "profile": "The flux inside each radius, over the sky around, grows until the star ends. "
               "How fast it grows is the size, and noise far out weighs little in it.",
    "again": "The first radius is a guess. The size found says how far to look, and it is "
             "measured again.",
    "size": "The FWHM read off the profile takes no model for granted. A gaussian or a Moffat "
            "fit is steadier on faint stars, and wrong where the star is not one.",
    "focus": "A parabola through the narrowest of a star and its neighbours has its bottom at "
             "that star's best focus. The mean of the stars goes by their light.",
}


class SpecfocusParams(TaskParams):
    images: list[str] = Field(..., description="Arcs, or other spectra of narrow lines, taken "
                                               "at several focuses.",
                              json_schema_extra={"positional": True})
    focus: str = Field("", description="The focus of each: a list as 400x-50 (from 400 by "
                                       "-50), 1-7x2 or 1,2,5, @file, or the header's "
                                       "keyword. Empty is 1, 2, 3...")
    corwidth: int = Field(20, ge=2, description="How far to move the spectrum, in pixels, "
                                                "both ways together: a little more than the "
                                                "lines are wide at their base.")
    level: float = Field(0.5, gt=0, le=100, description="Height at which the width is taken, "
                                                        "a fraction of the peak, or per cent "
                                                        "if above 1.")
    shifts: bool = Field(True, description="Measure how much the lines move along the slit.")
    dispaxis: Literal[1, 2] = Field(2, description="The dispersion runs along lines (1) or "
                                                   "columns (2). DISPAXIS in the header comes "
                                                   "first.")
    nspectra: int = Field(1, ge=1, description="Parts to cut the slit in.")
    ndisp: int = Field(1, ge=1, description="Parts to cut the dispersion in, of 100 pixels "
                                            "or more.")
    slit1: int | None = Field(None, description="Where the slit begins, in pixels.")
    slit2: int | None = Field(None, description="Where it ends.")
    logfile: str = Field("logfile", description="The results are added to this file; empty is "
                                                "none.")
    interactive: bool = Field(True, description="Show the graphs, and take the keys. With no "
                                                "screen the first graph goes to a file.")
    cursor: str = Field("", description="The graph's keys from a file instead of the window, "
                                        "'x y wcs key' a line, as IRAF's graphics cursor "
                                        "file.")
    device: str = Field("stdgraph", description="stdgraph: the window when there is a "
                                                "screen, else an SVG in this run's "
                                                "directory; a name ending in .svg writes the "
                                                "last graph there.")


@register
class Specfocus(Task[SpecfocusParams]):
    """IRAF's specfocus, from noao/obsutil/src/specfocus."""

    name = "specfocus"
    package = "obsutil"
    description = "The best focus of a spectrograph, from arcs taken at several."
    Params = SpecfocusParams

    def plan(self, params: SpecfocusParams) -> list[Step]:
        parts = params.nspectra * params.ndisp
        steps = [Step("sum", f"{params.nspectra} along the slit, {params.ndisp} along the "
                             "dispersion", why=WHY["sum"]),
                 Step("correlate", f"up to {(params.corwidth + 1) // 2} pixels each way",
                      why=WHY["correlate"])]
        if params.shifts and params.nspectra > 1:
            steps.append(Step("shift", "each against the middle one", why=WHY["shift"]))
        return [*steps, Step("best", f"for each of the {parts} samples, and the mean"
                             if parts > 1 else "the narrowest", why=WHY["best"])]

    def execute(self, params: SpecfocusParams) -> TaskResult:
        from ..core import iraffmt, specfocus, specfocusplot
        from ..core.provenance import _version

        lag = (params.corwidth + 1) // 2
        level = params.level / 100 if params.level > 1 else params.level
        level = max(0.05, min(0.95, level))
        frames = self._load(params, lag, level)
        specfocus.measure(frames, lag, params.shifts)
        first = frames[0]
        average = specfocus.Frame("Best", None, level, first.axis, first.x, first.y)
        best = specfocus.best_focus(frames, average)
        heading = f"harwood {_version()} {iraffmt.cnvtime()}"
        session = specfocusplot.Session(frames, average, best, lag, heading)
        outputs = self._graphs(params, session, specfocusplot.HELP)
        lines = [f"SPECFOCUS: {heading}",
                 *specfocus.report(average, session.best, frames, params.shifts)]
        if params.logfile.strip():
            with open(params.logfile.strip(), "a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
            outputs.append(Path(params.logfile.strip()))
        rows = [{"image": f.image, "focus": f.focus, "width": f.width} for f in frames]
        samples = [{"x": s.x, "y": s.y, "focus": s.focus, "width": s.width, "shift": s.shift}
                   for s in average.flat()]
        return TaskResult(data={"focus": average.focus, "width": average.width,
                                "best_image": session.best.image, "rows": rows,
                                "samples": samples},
                          outputs=outputs, stdout=lines, steps=self.plan(params),
                          warnings=self._doubts(frames, average, params))

    @staticmethod
    def _load(params, lag, level):
        import numpy as np

        from ..core import images, specfocus

        specs = _specs(params.images)
        values = specfocus.focus_values(params.focus, len(specs))
        if values is not None and len(values) < len(specs):
            advice.fail(f"Focus list ended prematurely: {len(values)} values for {len(specs)} "
                        "images", "give one for each, or a start and a step, as 400x-50")
        frames = []
        for k, spec in enumerate(specs):
            data, header = images.read(spec)
            if data.ndim > 2:
                advice.fail(f"{spec} has {data.ndim} axes", "give a plane of it, as "
                            "'cube.fits[*,*,1]'")
            if values is None:
                key = params.focus.strip().upper()
                if key not in header:
                    advice.fail(f"{spec} has no {key}, and '{params.focus}' is not a list of "
                                "focuses", "name the header's keyword, or give the values, as "
                                "400x-50")
                focus = float(header[key])
            else:
                focus = values[k]
            multi = ("multispec" in str(header.get("WAT0_001", "")).lower()
                     or str(header.get("CTYPE1", "")).upper().startswith("MULTISPE"))
            axis = 1 if data.ndim == 1 else int(header.get("DISPAXIS", params.dispaxis))
            data = np.atleast_2d(data)
            try:
                x, y, axis = specfocus.grid(data.shape, multi, axis, params.slit1,
                                            params.slit2, params.nspectra, params.ndisp)
            except ValueError as error:
                advice.fail(f"{spec}: {error}", "--slit1 and --slit2 are pixels of the image")
            size = (x if axis == 1 else y)[1]
            if size <= 2 * lag:
                advice.fail(f"{spec}: samples of {size} pixels are too short to be moved by "
                            f"{lag}", "check --dispaxis, or make --corwidth smaller")
            if frames and (x, y, axis) != (frames[0].x, frames[0].y, frames[0].axis):
                advice.fail("Input images have different formats",
                            f"{spec} is not as {frames[0].image}: take them apart")
            frame = specfocus.Frame(str(spec), focus, level, axis, x, y)
            specfocus.load(frame, data)
            flat = [s for s in frame.flat() if s.spectrum.min() == s.spectrum.max()]
            if flat or not np.isfinite(frame.spectra).all():
                advice.fail(f"{spec} has nothing to measure in part of it",
                            "leave the empty part of the slit out, with --slit1 and --slit2")
            frames.append(frame)
        return sorted(frames, key=lambda f: f.focus)

    @staticmethod
    def _graphs(params, session, keys) -> list[Path]:
        from ..core import display, igsfit, output

        device = params.device.strip()
        if device not in ("", "stdgraph") and not device.endswith(".svg"):
            advice.fail(f"no graphics device '{device}'",
                        "use stdgraph (the window, or a file without a screen) or a name "
                        "ending in .svg")
        if params.cursor:
            if not Path(params.cursor).is_file():
                advice.fail(f"cursor file '{params.cursor}' does not exist",
                            "write one key a line, 'x y wcs key', or leave it out for the "
                            "window", FileNotFoundError)
            for x, y, wcs, key, _ in igsfit.reads(
                    Path(params.cursor).read_text(encoding="utf-8")):
                session.key(key, x, y, wcs)
        elif not params.interactive:
            if not device.endswith(".svg"):
                return []
        elif not device.endswith(".svg") and display._autodetect() == "native":
            from ..viewer import page_panel

            page_panel.run(session, keys, "specfocus")
            return []
        name = device if device.endswith(".svg") else output.directory(
            "specfocus") / "specfocus.svg"
        return [session.page.write(name)]

    @staticmethod
    def _doubts(frames, average, params) -> list:
        doubts = []
        tried = sorted({f.focus for f in frames if f.width is not None})
        if average.focus is not None and len(tried) > 1:
            ends = [s for s in average.flat() if s.focus in (tried[0], tried[-1])]
            if ends:
                doubts.append(advice.warn(
                    f"the narrowest is the first or the last focus in {len(ends)} of "
                    f"{len(average.flat())} samples",
                    "the best may be past it: take more, on that side"))
        wide = max((s.width for f in frames for s in f.flat() if not s.deleted), default=0)
        if wide * 2 > params.corwidth:
            doubts.append(advice.warn(
                f"lines {wide:.1f} pixels wide, in a --corwidth of {params.corwidth}",
                f"give --corwidth {int(3 * wide + 1)}: with a short one the widest come out "
                "too narrow"))
        return doubts


class _SizeParams(TaskParams):
    images: list[str] = Field(..., description="Images with the stars.",
                              json_schema_extra={"positional": True})
    coords: Literal["center", "mark1", "markall"] = Field(
        "mark1", description="Which stars: the one at the centre of each image, those marked "
                             "in the first image, in all of them, or marked in each.")
    wcs: Literal["logical", "physical", "world"] = Field(
        "logical", description="The coordinates of --imagecur.")
    display: bool = Field(True, description="Show the images in the window.")
    frame: int = Field(1, ge=1, description="The window's frame to show them in.")
    level: float = Field(0.5, gt=0, le=100, description="The part of the flux whose radius is "
                                                        "measured; per cent if above 1.")
    size: Literal["Radius", "FWHM", "GFWHM", "MFWHM"] = Field(
        "FWHM", description="The size to show: the radius with --level of the flux, the FWHM "
                            "read off the profile, that of a gaussian, or of a Moffat.")
    beta: float | None = Field(None, ge=2.1, description="The Moffat's beta. Empty fits it.")
    scale: float = Field(1.0, gt=0, description="Size of a pixel, as in arcsec: the sizes "
                                                "are multiplied by it.")
    radius: float = Field(5.0, gt=0, description="Radius to measure in, in pixels, from 3.")
    sbuffer: float = Field(5.0, ge=0, description="From there to the sky, in pixels.")
    swidth: float = Field(5.0, gt=0, description="Width of the ring of sky, in pixels.")
    saturation: float | None = Field(None, description="Pixels from this value up are "
                                                       "saturated. Empty checks none.")
    ignore_sat: bool = Field(False, description="Leave the saturated stars out.")
    iterations: int = Field(2, ge=1, description="Times to measure: from the second on, "
                                                 "in three times the FWHM found.")
    xcenter: float | None = Field(None, description="The centre of the field, in pixels. "
                                                    "Empty is the image's.")
    ycenter: float | None = Field(None, description="The centre of the field, in pixels.")
    logfile: str = Field("logfile", description="The results are added to this file; empty is "
                                                "none.")
    imagecur: str = Field("", description="The stars from a file instead of the window: x y, "
                                          "or x y 1 key, a line; q goes to the next image.")
    graphcur: str = Field("", description="The graph's keys from a file, 'x y wcs key'.")
    interactive: bool = Field(True, description="Show the graphs, and take the keys. With no "
                                                "screen the first graph goes to a file.")
    device: str = Field("stdgraph", description="stdgraph: the window when there is a "
                                                "screen, else an SVG in this run's "
                                                "directory; a name ending in .svg writes the "
                                                "last graph there.")


class StarfocusParams(_SizeParams):
    focus: str = Field("1x1", description="The focus of each image, or of each exposure in "
                                          "one: a list as 3000x50, 1-7x2 or 1,2,5, or the "
                                          "header's keyword. With --fstep, the first one.")
    fstep: str = Field("", description="From a focus to the next, a number or a keyword.")
    nexposures: str = Field("1", description="Exposures in each image, a number or a keyword.")
    step: str = Field("30", description="Pixels between them, a number or a keyword.")
    direction: Literal["-line", "+line", "-column", "+column"] = Field(
        "-line", description="Which way the star went from one to the next.")
    gap: Literal["none", "beginning", "end"] = Field(
        "end", description="Where the double step is: after the first exposure, before the "
                           "last, or nowhere.")


class PsfmeasureParams(_SizeParams):
    coords: Literal["center", "mark1", "markall"] = Field(
        "markall", description="Which stars: the one at the centre of each image, those "
                               "marked in the first image, in all of them, or marked in "
                               "each.")


class _SizeTask(Task[_SizeParams]):
    """What starfocus and psfmeasure share, as in IRAF, where they are one procedure."""

    def _steps(self, params) -> list[Step]:
        where = {"center": "the star at the centre of each image",
                 "mark1": "the ones marked in the first image, in all of them",
                 "markall": "the ones marked in each image"}[params.coords]
        steps = [Step("mark", where, why=WHY["mark"]),
                 Step("measure", f"the flux inside each radius up to "
                                 f"{max(3, params.radius):g} pixels, over the sky from "
                                 f"{params.sbuffer:g} beyond it",
                      why=WHY["profile"])]
        if params.iterations > 1:
            steps.append(Step("measure again", f"{params.iterations - 1} times, in three "
                                               "times the FWHM", why=WHY["again"]))
        return [*steps, Step("size", params.size, why=WHY["size"])]

    def plan(self, params) -> list[Step]:
        return self._steps(params)

    def execute(self, params) -> TaskResult:
        from ..core import iraffmt, psfmeasure, starfocusplot
        from ..core.provenance import _version

        level = params.level / 100 if params.level > 1 else params.level
        sizes = psfmeasure.Measures(
            self.name, params.size, max(0.05, min(0.95, level)), params.beta, params.scale,
            params.radius, params.sbuffer, params.swidth, params.saturation,
            params.iterations, xcenter=params.xcenter, ycenter=params.ycenter)
        heading = f"harwood {_version()} {iraffmt.cnvtime()}"
        run = _Run(self.name, params, sizes, heading)
        run.measure_all()
        if not run.stars:
            advice.fail("No input data", "mark a star with m, or give the places with "
                                         "--imagecur")
        if run.marked > 1 or run.graphs != run.marked:
            sizes.organize(run.stars)
            run.graph(starfocusplot.Session(sizes, heading), last=True)
        if not sizes.kept():
            sizes.organize(run.stars)
        lines = [heading, *sizes.log()]
        outputs = list(run.outputs)
        if params.logfile.strip():
            with open(params.logfile.strip(), "a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
            outputs.append(Path(params.logfile.strip()))
        rows = [{"image": s.image, "x": s.x, "y": s.y, "focus": s.focus, "size": s.width,
                 "magnitude": sizes.magnitude(s.flux), "ellipticity": s.ellip, "pa": s.pa,
                 "saturated": s.nsat} for s in sizes.kept()]
        return TaskResult(data={"focus": sizes.focus, "size": sizes.width, "rows": rows,
                                "stars": [{"focus": g.focus, "size": g.width}
                                          for g in sizes.stars if g.n]},
                          outputs=outputs, stdout=lines, steps=self.plan(params),
                          warnings=run.warnings + self._doubts(sizes))

    @staticmethod
    def _doubts(sizes) -> list:
        tried = sorted({s.focus for s in sizes.kept() if s.focus is not None})
        ends = [g for g in sizes.stars
                if g.n and g.nf > 1 and g.focus in (tried[0], tried[-1])]
        if not ends:
            return []
        return [advice.warn(f"the narrowest is the first or the last focus in {len(ends)} of "
                            f"{sizes.nstars} stars",
                            "the best may be past it: take more, on that side")]


class _Run:
    """starfocus's loop over the images and the stars marked in them."""

    def __init__(self, name, params, sizes, heading) -> None:
        self.name, self.params, self.sizes, self.heading = name, params, sizes, heading
        self.stars: list = []
        self.warnings: list = []
        self.outputs: list[Path] = []
        self.marks: list[tuple[float, float]] = []
        self.marked = self.graphs = self.images = 0
        self.reads = self.keys = None
        self.window = None

    def _reads(self, name: str):
        from ..core import igsfit

        if not Path(name).is_file():
            advice.fail(f"cursor file '{name}' does not exist",
                        "write one place a line, 'x y', or leave it out for the window",
                        FileNotFoundError)
        text = Path(name).read_text(encoding="utf-8")
        lines = []
        for line in text.splitlines():
            words = line.split()
            # a comment, or the names of a table's columns
            if line.lstrip().startswith("#") or words == ["x", "y"]:
                continue
            if 2 <= len(words) <= 3 and not line.lstrip().startswith(":"):
                line = f"{words[0]} {words[1]} 1 m"
            lines.append(line)
        try:
            return iter(list(igsfit.reads("\n".join(lines))))
        except ValueError as error:
            advice.fail(f"cursor file '{name}': {error}",
                        "write one place a line, 'x y', or leave it out for the window",
                        ValueError)

    def measure_all(self) -> None:
        import numpy as np

        from ..core import images

        params, sizes = self.params, self.sizes
        specs = _specs(params.images)
        if params.graphcur:
            self.keys = self._reads(params.graphcur)
        if params.coords != "center":
            if params.imagecur:
                self.reads = self._reads(params.imagecur)
            else:
                self._open_window()
        self.focuses = self._focus_list(len(specs))
        for spec in specs:
            data, header = images.read(spec)
            if data.ndim != 2:
                advice.fail(f"{spec} has {data.ndim} axes", "give a plane of it, as "
                            "'cube.fits[*,*,1]'")
            self.images += 1
            self.data, self.header, self.spec = np.asarray(data), header, str(spec)
            self.integer = images.iraf_type(images.read_header(spec)) in ("short", "int",
                                                                          "long")
            ny, nx = data.shape
            if self.images == 1:
                sizes.ncols, sizes.nlines = nx, ny
                if sizes.xcenter is None:
                    sizes.xcenter = (nx + 1) / 2
                if sizes.ycenter is None:
                    sizes.ycenter = (ny + 1) / 2
            elif (nx, ny) != (sizes.ncols, sizes.nlines):
                self.warnings.append(advice.warn(
                    "Images have different sizes", "the plots over the field are drawn on the "
                    "first one's"))
            if params.coords == "center":
                same = self.focuses != "none"
                self.star(1 + (nx - 1) / 2, 1 + (ny - 1) / 2,
                          0 if same else self.images - 1)
            elif params.coords == "mark1" and self.images > 1:
                for number, (x, y) in enumerate(self.marks):
                    self.star(*self._place(x, y), number)
            else:
                self._mark()

    # ---- the focus and the exposures

    def _number(self, text: str, what: str) -> float:
        text = text.strip()
        try:
            return float(text)
        except ValueError:
            pass
        if text.upper() not in self.header:
            advice.fail(f"{self.spec} has no {text.upper()}, for --{what}",
                        "give a number, or a keyword of the header")
        return float(self.header[text.upper()])

    def _focus_list(self, count: int):
        """The list's values, None for a keyword, "none" when there is no focus."""
        from ..core import specfocus

        text = getattr(self.params, "focus", "").strip()
        if not text:
            return "none"
        if self.params.fstep.strip():
            return None
        return specfocus.focus_values(text, max(count, 1000))

    def _focus(self, exposure: int, exposures: int) -> float | None:
        if self.focuses == "none":
            return None
        # IRAF steps the focus in the exposures only: with one an image they all come out
        # with the first focus, not what its help says.
        number = self.images if exposures == 1 else exposure
        if self.params.fstep.strip():
            return (self._number(self.params.focus, "focus")
                    + (number - 1) * self._number(self.params.fstep, "fstep"))
        if self.focuses is None:
            return self._number(self.params.focus, "focus")
        if number > len(self.focuses):
            advice.fail(f"Focus list ended prematurely: {len(self.focuses)} values",
                        "give one for each, or a start and a step, as 3000x50")
        return self.focuses[number - 1]

    def star(self, x: float, y: float, number: int, graph: bool = False) -> list:
        """The star at a place, and its other exposures."""
        from ..core import psfmeasure, starfocusplot

        params, exposures, dx, dy = self.params, 1, 0.0, 0.0
        if self.name == "starfocus":
            exposures = int(self._number(params.nexposures, "nexposures"))
            step = self._number(params.step, "step")
            sign = -1 if params.direction.startswith("-") else 1
            dx, dy = ((0.0, sign * step) if params.direction.endswith("line")
                      else (sign * step, 0.0))
        found = []
        ny, nx = self.data.shape
        reach = max(3.0, params.radius)
        for k in range(1, exposures + 1):
            if k > 1:
                steps = 1 + (params.gap == "beginning" and k == 2
                             or params.gap == "end" and k == exposures)
                x, y = x + steps * dx, y + steps * dy
            if not (reach - 100 <= x <= nx - reach + 100
                    and reach - 100 <= y <= ny - reach + 100):
                continue
            star = psfmeasure.Star(self.spec, number, x, y, self._focus(k, exposures))
            try:
                self.sizes.measure(self.data, star, self.integer, self._saturated)
            except (ValueError, ZeroDivisionError, FloatingPointError) as error:
                self.warnings.append(advice.warn(
                    f"{self.spec} at ({x:.1f}, {y:.1f}): {error}",
                    "it is not measured: point at the star, and give a --radius that has it "
                    "all"))
                continue
            if star.moved > 1:
                self.warnings.append(advice.warn(
                    f"{self.spec}: the star at ({x:.1f}, {y:.1f}) was measured at "
                    f"({star.x:.1f}, {star.y:.1f})",
                    "a neighbour is in the second measure, in three times the FWHM: give "
                    "--iterations 1, or leave the star out"))
            found.append(star)
            x, y = star.x, star.y
        if found:
            self.stars += found
            self.marked += 1
            if graph:
                self.sizes.organize(found)
                self.graphs += 1
                self.graph(starfocusplot.Session(self.sizes, self.heading))
        return found

    def _saturated(self) -> None:
        if self.params.ignore_sat:
            raise ValueError("Saturated pixels found - ignoring object")
        self.warnings.append(advice.warn(
            f"{self.spec}: Saturated pixels found", "a saturated star is wider than it is: "
            "--ignore_sat leaves it out"))

    # ---- the marks

    def _place(self, x: float, y: float) -> tuple[float, float]:
        if self.params.wcs == "logical":
            return x, y
        import numpy as np

        from ..core import mwcs

        back = mwcs.logical_of if self.params.wcs == "world" else mwcs.logical_of_physical
        x, y = back(self.header, np.array([x, y], dtype=float))
        return float(x), float(y)

    def _mark_key(self, x: float, y: float, key: str, rest: str, say) -> bool:
        """An image cursor's read. False at the end of the image's."""
        if key == "q":
            return False
        if key == "?":
            say("m measures the star, g measures it and draws it, :show lists what there is, "
                "q goes on")
        elif key == ":":
            if rest.strip() and "show".startswith(rest.split()[0]) and self.stars:
                self.sizes.organize(self.stars)
                say("\n".join(self.sizes.log()))
        else:
            self.marks.append((x, y))
            for star in self.star(*self._place(x, y), len(self.marks) - 1, key == "g"):
                say(f"({star.x:.2f}, {star.y:.2f}) {self.sizes.size}={star.width:.2f}, "
                    f"e={star.ellip:.2f}")
        return True

    def _mark(self) -> None:
        if self.reads is not None:
            for x, y, _, key, rest in self.reads:
                if not self._mark_key(x, y, key, rest, lambda text: None):
                    return
            return
        window = self.window
        if self.params.display:
            screen = self.screen
            screen.show(self.data, self.header, name=self.spec, frame=self.params.frame)

        def key(name: str, x: float, y: float) -> bool:
            if name not in ("m", "g", "q", "?", " "):
                return False
            if not self._mark_key(float(x), float(y), name, "", window.log):
                window.examine_done.emit()
            return True

        def colon(text: str) -> str:
            self._mark_key(0.0, 0.0, ":", text.lstrip(":"), window.log)
            return ""

        window.key_hook, window.colon_hook = key, colon
        window.log(f"{self.name}, {self.spec}: m measures the star under the cursor, g draws "
                   "it too, q goes on")
        try:
            window.wait_for_examine()
        finally:
            window.key_hook = window.colon_hook = None

    def _open_window(self) -> None:
        from ..core import display

        self.screen = display.get(None)
        self.window = getattr(self.screen, "window", None)
        if self.window is None or not hasattr(self.window, "wait_for_examine"):
            advice.fail("There is no window to mark the stars in",
                        "run it where there is a screen, or give the places with --imagecur")

    # ---- the graphs

    def graph(self, session, last: bool = False) -> None:
        from ..core import display, output, starfocusplot

        device = self.params.device.strip()
        if device not in ("", "stdgraph") and not device.endswith(".svg"):
            advice.fail(f"no graphics device '{device}'",
                        "use stdgraph (the window, or a file without a screen) or a name "
                        "ending in .svg")
        if self.keys is not None:
            if len(session.sizes.all) > 1:
                for x, y, wcs, key, rest in self.keys:
                    session.key(key, x, y, wcs, rest)
                    if session.done:
                        break
        elif not self.params.interactive:
            if not device.endswith(".svg"):
                return
        elif not device.endswith(".svg") and display._autodetect() == "native":
            from ..viewer import page_panel

            page_panel.run(session, starfocusplot.help_of(self.name), self.name)
            return
        name = device if device.endswith(".svg") else output.directory(
            self.name) / f"{self.name}.svg"
        path = session.page.write(name)
        if path not in self.outputs:
            self.outputs.append(path)


@register
class Starfocus(_SizeTask):
    """IRAF's starfocus, from noao/obsutil/src/starfocus."""

    name = "starfocus"
    package = "obsutil"
    description = "The best focus of a telescope, from stars taken at several."
    Params = StarfocusParams

    def plan(self, params) -> list[Step]:
        return [*self._steps(params), Step("focus", "each star's, and their mean",
                                           why=WHY["focus"])]


@register
class Psfmeasure(_SizeTask):
    """IRAF's psfmeasure, from noao/obsutil/src/starfocus."""

    name = "psfmeasure"
    package = "obsutil"
    description = "The size and the shape of stars, over the field."
    Params = PsfmeasureParams
