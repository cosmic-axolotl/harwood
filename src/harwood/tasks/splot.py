"""splot -- onedspec's interactive spectrum plot and its measurements; and bplot, splot
over a list of spectra with its keys from files.

A spectrum (an IRAF onedspec or multispec, a line of a long slit, or harwood's own
spectrum file) and the keys that measure it: the cursor position, equivalent
widths, line fits and deblending, signal to noise, smoothing and arithmetic. The
measurements are core/splot.py, a port of IRAF's; they go to the terminal and to
the save_file, splot.log, as IRAF's do.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult

WHY = {
    "open": "The spectrum as onedspec opens it: a 1-D image's world system, a line of a "
            "long slit summed over nsum, a multispec aperture and its dispersion.",
    "keys": "Each key's measurement, in real as IRAF computes it: the cursor position, "
            "e, k, d, h, m and the rest.",
    "log": "The measurements appended to the save_file, with the date and the "
           "spectrum's name, as IRAF writes them.",
}


class SplotParams(TaskParams):
    images: list[str] = Field(..., description="Spectra to plot, one after the other.",
                              json_schema_extra={"positional": True})
    line: int | None = Field(None, description="Line or aperture to plot. Left out, asked "
                                               "for when the image has several.")
    band: int | None = Field(None, description="Band to plot. Left out, asked for when "
                                               "the image has several.")
    units: str = Field("", description="Coordinate units: angstroms, nm, km/s 6563 "
                                       "angstroms... Empty: the image's own.")
    options: str = Field("auto wreset", description="auto, zero, xydraw, histogram, "
                                                    "nosysid, wreset, flip, overplot.")
    xmin: float | None = Field(None, description="Left end of the first graph.")
    xmax: float | None = Field(None, description="Right end of the first graph.")
    ymin: float | None = Field(None, description="Bottom of the first graph.")
    ymax: float | None = Field(None, description="Top of the first graph.")
    save_file: str = Field("splot.log", description="Where the measurements are "
                                                    "appended. Empty: nowhere.")
    nerrsample: int = Field(0, ge=0, description="Monte-Carlo samples for the errors of k "
                                                 "and d (below 10: none).")
    sigma0: float | None = Field(None, description="Constant noise, for the errors.")
    invgain: float | None = Field(None, description="Inverse gain, for the errors.")
    function: Literal["spline3", "legendre", "chebyshev", "spline1"] = Field(
        "spline3", description="Continuum function of the t key.")
    order: int = Field(1, ge=1, description="Continuum order of the t key.")
    low_reject: float = Field(2.0, ge=0, description="t: low rejection, in sigmas.")
    high_reject: float = Field(4.0, ge=0, description="t: high rejection, in sigmas.")
    niterate: int = Field(10, ge=0, description="t: rejection iterations.")
    grow: float = Field(1.0, ge=0, description="t: rejection growing radius.")
    markrej: bool = Field(True, description="t: mark the rejected points.")
    caldir: str = Field("", description="y: the directory of the standard stars' "
                                        "fluxes, onedstds$spec50cal/ for one of IRAF's. "
                                        "Empty: every directory harwood ships.")
    fnuzero: float = Field(3.68e-20, description="y: the flux of magnitude zero, "
                                                 "per hertz.")
    dispaxis: Literal[1, 2, 3] = Field(1, description="A 2-D image's dispersion axis when "
                                                      "it has no DISPAXIS (onedspec's).")
    nsum: str = Field("1", description="Lines (and bands) summed for a 2-D image's "
                                       "spectrum: '5' or '5 3' (onedspec's).")
    gcommands: str = Field("", description="Cursor commands, 'x y wcs key' a line (\\040 "
                                           "a space) or ':command', instead of the window.")
    answers: str = Field("", description="With gcommands: a file of what splot's "
                                         "questions read, a line each (boxsize, "
                                         "constant, next_image...).")


@register
class Splot(Task[SplotParams]):
    """IRAF's splot, from noao/onedspec/splot: the spectrum opened as onedspec opens
    it and each key's measurement as IRAF computes it -- what it prints and what it
    logs identical to IRAF 2.18's on 38 cursor files; the keys pressed in its window,
    or read from a cursor file (--gcommands)."""

    name = "splot"
    package = "onedspec"
    description = "Plot and measure spectra with the cursor's keys."
    Params = SplotParams

    def plan(self, params: SplotParams) -> list[Step]:
        return [Step("open", ", ".join(params.images), why=WHY["open"]),
                Step("keys", params.gcommands or "the window", why=WHY["keys"]),
                Step("log", params.save_file or "nowhere", why=WHY["log"])]

    def execute(self, params: SplotParams) -> TaskResult:
        from ..core import splot

        nsum = [int(w) for w in params.nsum.split()] or [1]
        values = params.model_dump()
        values["nsum"] = (nsum[0], nsum[1] if len(nsum) > 1 else nsum[0])
        images = [str(i) for group in params.images for i in group.split(",")]
        if not params.gcommands:
            from ..viewer import splot_panel

            panel = splot_panel.run(values, images)
            session = panel.session
            if panel.error is not None:
                advice.fail(f"splot stopped: {panel.error}", "see the message above")
        else:
            cursor = Path(params.gcommands)
            if not cursor.is_file():
                advice.fail(f"{cursor} does not exist", "give the cursor file's path",
                            FileNotFoundError)
            answers = []
            if params.answers:
                answers = Path(params.answers).read_text(encoding="utf-8").splitlines()
            session = splot.Splot(values, iter(answers))
            session.run(images, splot.cursor_reads(cursor.read_text(encoding="utf-8")))
        written = []
        if session.log and params.save_file:
            with open(params.save_file, "a", encoding="utf-8") as fd:
                fd.writelines(line + "\n" for line in session.log)
            written.append(Path(params.save_file))
        data: dict = {"text": session.out.splitlines()}
        warnings = [advice.warn(line, "see the splot manual") for line in
                    session.err.splitlines() if line.strip()]
        return TaskResult(outputs=written, steps=self.plan(params), data=data,
                          warnings=warnings, history=[])


BWHY = {
    "list": "Every aperture of every image, or those asked for, one after the other.",
    "keys": "splot run on each, its keys read from the cursor files, taken in turn and begun "
            "again when they end; what a key would ask is answered by a parameter.",
    "graphs": "Each graph splot draws, with the fits its keys drew over it, in a file of its "
              "own.",
}


class BplotParams(TaskParams):
    images: list[str] = Field(..., description="Spectra to plot. Commas, globs and @lists "
                                               "expand.",
                              json_schema_extra={"positional": True})
    apertures: str = Field("", description="Apertures or lines to plot (1,3-5); all when "
                                           "empty.")
    band: int = Field(1, ge=1, description="Band to plot of a 3-D image.")
    graphics: str = Field("", description="The directory the graphs go to, an SVG each. "
                                          "Empty: this run's.")
    pages: Literal["all", "last"] = Field(
        "all", description="all: every graph splot draws, the one it opens with among them, "
                           "as IRAF's; last: only each spectrum's last.")
    cursor: str = Field("", description="Cursor files, taken in turn: 'x y 1 key' a line "
                                        "(\\040 a space) or ':command'. Commas, globs and "
                                        "@lists expand. Empty: the graph alone.")
    next_image: str = Field("", description="g: the image to go to.")
    new_image: str = Field("", description="i: the image to write; {image} and {ap} in it "
                                           "are the spectrum's.")
    overwrite: bool = Field(True, description="i: write over an image that is there.")
    spec2: str = Field("", description="f's + - * /: the second spectrum.")
    constant: float | None = Field(None, description="f's p and m: the constant.")
    wavelength: float | None = Field(None, description="u, and d's t: the dispersion "
                                                       "coordinate.")
    linelist: str = Field("", description="d's f: the file of line positions.")
    wstart: float | None = Field(None, description="p: the starting wavelength.")
    wend: float | None = Field(None, description="p: the ending wavelength.")
    dw: float | None = Field(None, description="p: the wavelength per pixel, for the end "
                                               "not given.")
    boxsize: int = Field(2, ge=1, description="s: the smoothing box; an even one is made "
                                              "odd, one more.")
    star_name: str = Field("", description="y: the standard star.")
    units: str = Field("", description="Coordinate units: angstroms, nm, km/s 6563 "
                                       "angstroms... Empty: the image's own.")
    options: str = Field("auto wreset", description="auto, zero, xydraw, histogram, "
                                                    "nosysid, wreset, flip, overplot.")
    xmin: float | None = Field(None, description="Left end of the first graph.")
    xmax: float | None = Field(None, description="Right end of the first graph.")
    ymin: float | None = Field(None, description="Bottom of the first graph.")
    ymax: float | None = Field(None, description="Top of the first graph.")
    save_file: str = Field("splot.log", description="Where the measurements are "
                                                    "appended. Empty: nowhere.")
    nerrsample: int = Field(0, ge=0, description="Monte-Carlo samples for the errors of k "
                                                 "and d (below 10: none).")
    sigma0: float | None = Field(None, description="Constant noise, for the errors.")
    invgain: float | None = Field(None, description="Inverse gain, for the errors.")
    function: Literal["spline3", "legendre", "chebyshev", "spline1"] = Field(
        "spline3", description="Continuum function of the t key.")
    order: int = Field(1, ge=1, description="Continuum order of the t key.")
    low_reject: float = Field(2.0, ge=0, description="t: low rejection, in sigmas.")
    high_reject: float = Field(4.0, ge=0, description="t: high rejection, in sigmas.")
    niterate: int = Field(10, ge=0, description="t: rejection iterations.")
    grow: float = Field(1.0, ge=0, description="t: rejection growing radius.")
    markrej: bool = Field(True, description="t: mark the rejected points.")
    caldir: str = Field("", description="y: the directory of the standard stars' "
                                        "fluxes, onedstds$spec50cal/ for one of IRAF's. "
                                        "Empty: every directory harwood ships.")
    fnuzero: float = Field(3.68e-20, description="y: the flux of magnitude zero, "
                                                 "per hertz.")
    dispaxis: Literal[1, 2, 3] = Field(1, description="A 2-D image's dispersion axis when "
                                                      "it has no DISPAXIS (onedspec's).")
    nsum: str = Field("1", description="Lines (and bands) summed for a 2-D image's "
                                       "spectrum: '5' or '5 3' (onedspec's).")


@register
class Bplot(Task[BplotParams]):
    """IRAF's bplot, noao/onedspec/bplot.cl: splot over a list of spectra -- what it prints,
    logs and writes and each graph's window identical to IRAF 2.18's on 30 cases."""

    name = "bplot"
    package = "onedspec"
    description = "Plot and measure many spectra with splot's keys read from files."
    Params = BplotParams

    def plan(self, params: BplotParams) -> list[Step]:
        return [Step("list", ", ".join(params.images), why=BWHY["list"]),
                Step("keys", params.cursor or "q", why=BWHY["keys"]),
                Step("graphs", params.graphics or "this run's directory", why=BWHY["graphs"]),
                Step("log", params.save_file or "nowhere", why=WHY["log"])]

    def execute(self, params: BplotParams) -> TaskResult:
        from ..core import bplot, output, shdr
        from ..core import images as names

        sums = [int(w) for w in params.nsum.split()] or [1]
        nsum = (sums[0], sums[1] if len(sums) > 1 else sums[0])
        cursors = []
        for spec in names.expand(params.cursor) if params.cursor else []:
            path = Path(str(spec))
            if not path.is_file():
                advice.fail(f"{path} does not exist", "give the cursor files' paths",
                            FileNotFoundError)
            cursors.append(path.read_text(encoding="utf-8"))
        warnings, spectra = [], []
        for spec in names.expand(params.images):
            image = str(spec)
            try:
                found = bplot.apertures(image, params.apertures, params.dispaxis, nsum)
            except (OSError, ValueError, shdr.ShdrError):
                warnings.append(advice.warn(f"Cannot open image ({image})",
                                            "check its name; the others were plotted"))
                continue
            if not found:
                warnings.append(advice.warn(
                    f"{image} has none of the apertures {params.apertures}",
                    "slist lists the ones it has"))
            spectra += [(image, aperture) for aperture in found]
        if not spectra:
            advice.fail("there is no spectrum to plot", "check the images and --apertures")
        if len(cursors) > len(spectra):
            warnings.append(advice.warn(
                f"{len(cursors)} cursor files for {len(spectra)} spectra: the last ones were "
                "not used", "give one for each spectrum, or fewer to go round"))

        values = params.model_dump()
        values["nsum"] = nsum
        given = {name: values.pop(name) for name in (
            "next_image", "new_image", "overwrite", "spec2", "constant", "wavelength",
            "linelist", "wstart", "wend", "dw", "boxsize", "star_name")}
        # p with one end and the step: the other end is INDEF, as splot is told by hand
        ends = {name: "INDEF" for name in ("wstart", "wend")
                if given[name] is None and given["dw"] is not None}
        given = {name: str(value) for name, value in given.items() if value not in ("", None)}
        given.update(ends)

        written: list[Path] = []
        said: list[str] = []
        logged = False
        taken: dict[str, int] = {}
        for done in bplot.run(spectra, cursors, values, given):
            session = done.session
            if session.log and params.save_file:
                with open(params.save_file, "a", encoding="utf-8") as fd:
                    fd.writelines(line + "\n" for line in session.log)
                logged = True
            where = f"{done.image} aperture {done.aperture}"
            if done.unanswered:
                advice.fail(f"{where}: a key asks for {done.unanswered}, which was not given",
                            f"give --{done.unanswered.replace('_', '-')}, or take the key out "
                            "of the cursor file" if done.unanswered in BplotParams.model_fields
                            else "take the key out of the cursor file: bplot does not ask")
            said += session.out.splitlines()
            warnings += [advice.warn(f"{where}: {line}", "see the splot manual")
                         for line in session.err.splitlines() if line.strip()]
            pages = done.pages[-1:] if params.pages == "last" else done.pages
            if not pages:
                continue
            folder = Path(params.graphics) if params.graphics else output.directory("bplot")
            root = f"{Path(done.image.split('[')[0]).stem}.{done.aperture:04d}"
            # the same name from another directory, or the same spectrum again
            taken[root] = taken.get(root, 0) + 1
            if taken[root] > 1:
                root += f"-{taken[root]}"
            for k, page in enumerate(pages, 1):
                name = root + (f".{k}" if len(pages) > 1 else "") + ".svg"
                written.append(page.write(folder / name))
        if logged:
            written.append(Path(params.save_file))
        return TaskResult(outputs=written, steps=self.plan(params),
                          data={"spectra": len(spectra), "text": said}, warnings=warnings,
                          history=[])
