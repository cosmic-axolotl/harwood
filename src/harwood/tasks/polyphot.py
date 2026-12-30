"""The rest of IRAF's apphot: fitpsf, polyphot, polymark and aptest.

The first three are ports in core.fitpsf and core.polyphot; phot, center and
the others are in tasks.photometry, and lend these their parameters.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult
from .photometry import (
    _CENTER_FIX,
    _SKY_FIX,
    APWHY,
    WHY,
    _CenterPars,
    _centerpars,
    _DataPars,
    _datapars,
    _drive,
    _flags,
    _Interactive,
    _need_coords,
    _observed,
    _said,
    _sky_extras,
    _sky_sources,
    _SkyPars,
    _skypars,
)

YWHY = {
    "fit": "A gaussian on a constant sky says in a few numbers what the star looks like: "
           "where it is, how wide, how bright. Every pixel of the box counts by its own "
           "noise, so a neighbour in the box pulls the fit, and nreject drops what the model "
           "cannot follow. Real stars have wings a gaussian has not, so its sigma leans on "
           "the size of the box: compare only fits made with the same one.",
    "moments": "The moments ask for no model: the light above the lowest pixel of the box, "
               "its mean position, its spread, its flattening and its direction. The spread "
               "takes in whatever noise and neighbours the box has, so it is wider than the "
               "star's and grows with the box.",
    "polygons": "A circle suits a star. A galaxy, a jet or a star against a neighbour has an "
                "outline of its own, and a polygon follows it.",
    "polygon": "The light inside the outline, line by line of the image, with the fraction of "
               "each pixel at the ends, minus the sky over the same area.",
    "mark": "Drawing the outlines once and keeping them in a file is what lets the same "
            "region be measured in every filter and every night.",
    "aptest": "The tasks of the package run one after another on IRAF's own test image, and "
              "what each one writes is compared with what IRAF 2.18 wrote, line by line: a "
              "way to know that this installation measures what it should.",
    "log": "Each task's own file, one after the other, as IRAF's aptest writes them: what to "
           "read when a line is not the same.",
}


# ------------------------------------------------------------------- fitpsf


class FitpsfParams(_DataPars, _Interactive):
    image: str = Field(..., description="Image to measure.")
    box: float = Field(..., gt=0, description="Width of the box fitted, in scale units. "
                                              "Three or four FWHM.",
                       json_schema_extra={"positional": True})
    coords: Path | None = Field(None, description="Coordinates of the stars, 1-based (x, y), "
                                                  "from daofind. Optional with the cursor.")
    output: Path | None = Field(None, description="Table of the fits. Left out: obj.psf in "
                                                  "this run's directory, as in IRAF.")
    function: Literal["radgauss", "elgauss", "moments"] = Field(
        "radgauss", description="radgauss, a round gaussian; elgauss, an elliptical one, with "
                                "its position angle; moments, no model: the radius of "
                                "gyration, ellipticity and angle of the light in the box.")
    maxiter: int = Field(50, ge=1, description="Most iterations of the fit.")
    nreject: int = Field(0, ge=0, description="Times the pixels far from the model are "
                                              "dropped and it is fitted again.")
    kreject: float = Field(3.0, gt=0, description="How far is far, in sigma of the fit.")
    format: Literal["harwood", "iraf"] = Field(
        "harwood", description="harwood writes an ECSV table at full precision; iraf writes "
                               "IRAF's own .psf text file, rounded as IRAF rounds it.")


_FIT_FIX = ("look at the flagged rows (ier); a wider --box gives the fit more to hold, and a "
            "star at the edge or saturated (--datamax) is better left out")


@register
class Fitpsf(Task[FitpsfParams]):
    """Fit a gaussian, round or elliptical, to each star, or take its moments:
    centre, width, flattening, angle, amplitude and the sky under it. A table
    of these over a frame shows the focus, the tracking and the seeing."""

    name = "fitpsf"
    package = "apphot"
    description = "Fit a gaussian, round or elliptical, or moments to each star."
    Params = FitpsfParams

    def plan(self, params: FitpsfParams) -> list[Step]:
        what = f"{params.function} in a box of {params.box:g}"
        if params.function != "moments" and params.nreject:
            what += f", rejecting at {params.kreject:g} sigma up to {params.nreject} times"
        return [Step("read", f"{params.image} and {params.coords}", why=WHY["read"]),
                Step("fit", what,
                     why=YWHY["moments" if params.function == "moments" else "fit"]),
                Step("write", str(params.output or "obj.psf in this run's directory"),
                     why=WHY["write"])]

    def execute(self, params: FitpsfParams) -> TaskResult:
        import numpy as np

        from ..core import apphot_text, catalog, fitpsf, images, output, provenance

        data, header = images.read(params.image)
        dpars = _datapars(params, header)
        pars = fitpsf.PsfPars(params.function, params.box, params.maxiter, params.nreject,
                              params.kreject)
        cursor = params.interactive or params.icommands
        stars = []
        if params.coords is not None or not cursor:
            x, y = catalog.coordinates(catalog.read(_need_coords(params)), params.coords)
            stars = [(float(a), float(b)) for a, b in zip(x, y, strict=True)]
        session = fitpsf.Session(data, dpars, pars, stars)
        if cursor:
            _drive(session, data, header, params)
        else:
            session.key("l")
        rows = session.rows
        destination = params.output or output.named_for(params.image, ".psf")
        coords = Path(params.coords).name if params.coords else ""
        if params.format == "iraf":
            apphot_text.write_psf(destination, _said(params, dpars), Path(params.image).name,
                                  coords, rows)
        else:
            catalog.write(self._table(rows, dpars), destination,
                          harwood_image=str(params.image), harwood_function=params.function,
                          harwood_box=params.box,
                          harwood_call=provenance.current_stamp() or "")
        steps = self.plan(params)
        good = [r for r in rows if r.fit.ier == fitpsf.OK]
        widths = [r.fit.fwhm for r in good if math.isfinite(r.fit.fwhm)]
        steps[1].measured = {"stars": len(rows), "fitted": len(good)}
        if widths:
            steps[1].measured["FWHM"] = (f"{np.median(widths):.3f} px, "
                                         f"{min(widths):.3f} to {max(widths):.3f}")
        warnings = _flags([r.fit.ier for r in rows], "ier", _FIT_FIX)
        data_out: dict = {"stars": len(rows),
                          "fwhm": float(np.median(widths)) if widths else None}
        if session.messages:
            data_out["text"] = session.messages
        return TaskResult(outputs=[destination], steps=steps, warnings=warnings, data=data_out)

    @staticmethod
    def _table(rows, dpars):
        from astropy.table import Table

        from ..core import fitpsf

        table = Table({"id": [r.id for r in rows], "lid": [r.lid for r in rows],
                       "xinit": [r.xinit for r in rows], "yinit": [r.yinit for r in rows]})
        # The cursor may have changed the function: each has its own columns.
        order = ("x", "y", "rsigma", "xsigma", "ysigma", "rgyrat", "ellip", "rot", "amplitude",
                 "sky")
        names = [n for n in order if any(n in r.fit.values for r in rows)]
        if any(r.fit.function != "moments" for r in rows):
            table["fwhm"] = [r.fit.fwhm for r in rows]
        for name in names:
            table[name] = [r.fit.values.get(name, math.nan) for r in rows]
        for name in names:
            if any(r.fit.function != "moments" and name in fitpsf.NAMES[r.fit.function]
                   for r in rows):
                table[f"{name}_err"] = [r.fit.errors.get(name, math.nan) for r in rows]
        table["function"] = [r.fit.function for r in rows]
        table["npix"] = [r.fit.npix for r in rows]
        table["nrej"] = [r.fit.nreject for r in rows]
        table["ier"] = [r.fit.ier for r in rows]
        return table


# ----------------------------------------------------------------- polyphot


class PolyphotParams(_DataPars, _CenterPars, _SkyPars, _Interactive):
    image: str = Field(..., description="Image to measure.")
    polygons: Path | None = Field(
        None, description="File of polygons: a vertex a line, x and y counted from 1, and a "
                          "semicolon on a line of its own after each polygon, as polymark "
                          "writes it. Optional with the cursor.",
        json_schema_extra={"positional": True})
    coords: Path | None = Field(
        None, description="Where to centre the polygon, any number of places; a semicolon "
                          "goes on to the next polygon. Left out, each is measured where it "
                          "is.")
    output: Path | None = Field(None, description="Photometry table to write. Left out: "
                                                  "obj.ply in this run's directory.")
    zmag: float = Field(25.0, description="Zero point of the instrumental magnitude scale.")
    skyfile: str = Field(
        "", description="Sky values for salgorithm file: one 'x y msky stdev sskew nsky "
                        "nsrej' line per polygon, in their order.")
    format: Literal["harwood", "iraf"] = Field(
        "harwood", description="harwood writes an ECSV table at full precision; iraf writes "
                               "IRAF's own .ply text file, rounded as IRAF rounds it.")


_POLY_FIX = ("look at the flagged rows (pier); a polygon off the image loses that light, and "
             "bad pixels follow --datamin/--datamax")


@register
class Polyphot(Task[PolyphotParams]):
    """The magnitude inside polygons: phot with an outline of your own in place
    of the circle, for what is not round. The centre moves the outline, the
    sky comes from an annulus around it, as in phot."""

    name = "polyphot"
    package = "apphot"
    description = "Photometry inside polygons."
    Params = PolyphotParams

    def plan(self, params: PolyphotParams) -> list[Step]:
        return [Step("read", str(params.image), why=WHY["read"]),
                Step("polygons", str(params.polygons or "drawn with the cursor")
                     + (f", about each centre in {params.coords}" if params.coords else ""),
                     why=YWHY["polygons"]),
                Step("center", params.calgorithm if params.calgorithm != "none"
                     else "none: the polygons stay where they are", why=APWHY["center"]),
                Step("sky", f"{params.salgorithm} over the annulus {params.annulus:g}.."
                            f"{params.annulus + params.dannulus:g}" + _sky_extras(params),
                     why=APWHY["sky"]),
                Step("measure", "the light inside each", why=YWHY["polygon"]),
                Step("calibrate", f"zmag={params.zmag:g}, epadu={params.epadu:g}",
                     why=APWHY["calibrate"]),
                Step("write", str(params.output or "obj.ply in this run's directory"),
                     why=WHY["write"])]

    def execute(self, params: PolyphotParams) -> TaskResult:
        import numpy as np

        from ..core import apphot_text, catalog, images, mef, output, polyphot, provenance

        cursor = params.interactive or params.icommands
        if params.polygons is None and not cursor:
            advice.fail("no polygons to measure",
                        "draw them with polymark, or here with --interactive")
        polygons = polyphot.read_polygons(params.polygons) if params.polygons else []
        if params.polygons and not polygons:
            advice.fail(f"{params.polygons} has no polygon",
                        "it needs a vertex a line, three or more, and a line with a "
                        "semicolon after each polygon")
        groups = polyphot.read_groups(params.coords) if params.coords else None
        listed = polyphot.objects(polygons, groups)
        data, header = images.read(params.image)
        _, _, variance, quality = mef.load(params.image)
        dpars = _datapars(params, header)
        graph, skyfile = _sky_sources(params)
        session = polyphot.Session(data, dpars, _centerpars(params), _skypars(params),
                                   params.zmag, listed, graph, skyfile, variance, quality)
        if cursor:
            _drive(session, data, header, params)
        else:
            session.key("l")
        rows = session.rows
        observed, notes = _observed(params, header)
        destination = params.output or output.named_for(params.image, ".ply")
        if params.format == "iraf":
            apphot_text.write_polygons(
                destination, _said(params, dpars), Path(params.image).name,
                Path(params.coords).name if params.coords else "",
                Path(params.polygons).name if params.polygons else "", observed, dpars.itime,
                rows)
        else:
            catalog.write(self._table(rows, dpars, observed, variance, quality), destination,
                          harwood_image=str(params.image), harwood_zmag=params.zmag,
                          harwood_itime=dpars.itime,
                          harwood_merr="the image's VAR" if variance is not None
                          else "IRAF's model: epadu and the sky",
                          harwood_call=provenance.current_stamp() or "")

        steps = self.plan(params)
        by_action = {step.action: step for step in steps}
        by_action["polygons"].measured = {"polygons": len(polygons), "measured": len(rows)}
        mags = np.array([r.sum.mag for r in rows], dtype=float)
        good = np.isfinite(mags)
        if good.any():
            areas = [r.sum.area for r in rows]
            by_action["measure"].measured = {
                "area": f"{min(areas):.1f} to {max(areas):.1f} px"}
            by_action["calibrate"].measured = {
                "magnitudes": f"{mags[good].min():.2f} to {mags[good].max():.2f}"}
        warnings = self._warnings(rows, params, dpars, polygons, groups, notes)
        return TaskResult(outputs=[destination], steps=steps, warnings=warnings,
                          data={"polygons": len(rows), "measured": int(good.sum()),
                                **({"text": session.messages} if session.messages else {})})

    @staticmethod
    def _warnings(rows, params, dpars, polygons, groups, notes) -> list:
        warnings = (_flags([r.center.ier for r in rows], "cier", _CENTER_FIX)
                    + _flags([r.sky.ier for r in rows], "sier", _SKY_FIX)
                    + _flags([r.sum.ier for r in rows], "pier", _POLY_FIX)
                    + [advice.warn(n, "name the keyword the headers use, or give the value "
                                      "(xairmass, ifilter, otime).") for n in notes])
        reach = max((float(r.polygon.minrad) for r in rows if r.polygon is not None),
                    default=0.0)
        if (params.salgorithm not in ("constant", "file")
                and reach > params.annulus * dpars.scale):
            warnings.append(advice.warn(
                f"the sky annulus starts at {params.annulus:g}, inside a polygon that reaches "
                f"{reach / dpars.scale:.1f} from its centre: its own light is in its sky.",
                f"give --annulus {math.ceil(reach / dpars.scale)} or more."))
        if groups is not None and len(groups) > len(polygons):
            warnings.append(advice.warn(
                f"{params.coords} has {len(groups)} groups of centres and {params.polygons} "
                f"only {len(polygons)} polygons: the last groups were not measured.",
                "a semicolon in the coordinates goes on to the next polygon; take out the "
                "ones that are not needed, or add the polygons."))
        return warnings

    @staticmethod
    def _table(rows, dpars, observed, variance, quality):
        import numpy as np
        from astropy.table import Table

        table = Table({"id": [r.id for r in rows], "lid": [r.lid for r in rows],
                       "pid": [r.polygon.number if r.polygon else 0 for r in rows],
                       "xinit": [r.xinit for r in rows], "yinit": [r.yinit for r in rows]})
        for name, attr in (("x", "x"), ("y", "y"), ("xshift", "xshift"), ("yshift", "yshift"),
                           ("xerr", "xerr"), ("yerr", "yerr"), ("cier", "ier")):
            table[name] = [getattr(r.center, attr) for r in rows]
        for name, attr in (("msky", "value"), ("stdev", "sigma"), ("sskew", "skew"),
                           ("nsky", "nsky"), ("nsrej", "nreject"), ("sier", "ier")):
            table[name] = [getattr(r.sky, attr) for r in rows]
        table["itime"] = np.full(len(rows), dpars.itime)
        for name, value in observed.items():
            table[name] = [value] * len(rows)
        for name, attr in (("sum", "flux"), ("area", "area"), ("flux", "net"), ("mag", "mag"),
                           ("merr", "merr")):
            table[name] = [getattr(r.sum, attr) for r in rows]
        if variance is not None:
            # As phot's: the error the image's own variance gives, and IRAF's beside it.
            table["merr_model"] = table["merr"]
            errors = []
            for r in rows:
                level = (r.sky.sigma ** 2 * r.sum.area ** 2 / r.sky.nsky
                         if r.sky.nsky > 0 and np.isfinite(r.sky.sigma) else 0.0)
                errors.append(math.sqrt(r.sum.variance + level)
                              if r.sum.variance is not None else math.nan)
            table["ferr"] = errors
            table["merr"] = [1.0857 * e / r.sum.net if r.sum.net > 0 and np.isfinite(r.sum.mag)
                             else math.nan for e, r in zip(errors, rows, strict=True)]
        if quality is not None and np.any(quality):
            table["pdq"] = [r.sum.dq or 0 for r in rows]
        table["pier"] = [r.sum.ier for r in rows]
        table["minrad"] = [float(r.polygon.minrad) if r.polygon else math.nan for r in rows]
        table["nver"] = [len(r.polygon.x) if r.polygon else 0 for r in rows]
        return table


# ----------------------------------------------------------------- polymark


class PolymarkParams(_Interactive):
    image: str = Field(..., description="Image to draw on.")
    polygons: Path | None = Field(
        None, description="File of polygons to write, polyphot's. One that exists is kept: "
                          "its polygons can be shown, and the new ones go after them. Left "
                          "out: obj.ver in this run's directory.",
        json_schema_extra={"positional": True})
    coords: Path | None = Field(
        None, description="File of the centres marked for each polygon. Left out: obj.coo in "
                          "this run's directory.", json_schema_extra={"positional": True})
    interactive: bool = Field(True, description="Draw in the window. With icommands, the keys "
                                                "come from the file instead.")


@register
class Polymark(Task[PolymarkParams]):
    """Draw polygons on the image, for polyphot: g and a space at each vertex, q
    to close it, and a space wherever that outline is to be measured."""

    name = "polymark"
    package = "apphot"
    description = "Draw polygons on an image, for polyphot."
    Params = PolymarkParams

    def plan(self, params: PolymarkParams) -> list[Step]:
        return [Step("read", params.image, why=WHY["read"]),
                Step("mark", f"the keys, from {params.icommands or 'the window'}",
                     why=YWHY["mark"]),
                Step("write", f"{params.polygons or 'obj.ver'} and "
                              f"{params.coords or 'obj.coo'}", why=WHY["write"])]

    def execute(self, params: PolymarkParams) -> TaskResult:
        from ..core import images, output, polyphot

        data, header = images.read(params.image)
        polygons = Path(params.polygons or output.named_for(params.image, ".ver"))
        coords = Path(params.coords or output.named_for(params.image, ".coo"))
        listed = polyphot.read_polygons(polygons) if polygons.exists() else []
        session = polyphot.Marking(listed=listed)
        _drive(session, data, header, params)

        outputs, warnings = [], []
        if session.ncoords:
            session.coords += ";\n"
        for path, text in ((polygons, session.polygons), (coords, session.coords)):
            if text:
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(text)
                outputs.append(path)
        if not outputs:
            warnings.append(advice.warn(
                "nothing was written: a polygon goes to the file at the space bar pressed "
                "after it is closed.",
                "press g, a space at each vertex, q, and then a space where it is to be "
                "measured."))
        steps = self.plan(params)
        steps[1].measured = {"polygons": session.npolygons, "centres": session.ncoords}
        return TaskResult(outputs=outputs, steps=steps, warnings=warnings,
                          data={"polygons": session.npolygons, "centres": session.ncoords,
                                **({"text": session.messages} if session.messages else {})})


# ------------------------------------------------------------------- aptest

_DATA = Path(__file__).resolve().parent.parent / "data" / "iraf"
#: The lines of a file that say who ran it and when.
_WHO = ("#K IRAF ", "#K USER ", "#K HOST ", "#K DATE ", "#K TIME ")


class AptestParams(TaskParams):
    imname: str = Field(..., description="Name of the test image to make, and the stem of "
                                         "every file the test writes.")
    aplogfile: Path | None = Field(None, description="The log. Left out, imname.log.")
    applotfile: Path | None = Field(None, description="IRAF's plot file of the profiles: "
                                                      "accepted, not written.")


@register
class Aptest(Task[AptestParams]):
    """IRAF's aptest: apphot's tasks run on IRAF's test image. IRAF leaves the
    log for you to read; here each task's part of it is also compared with
    what IRAF 2.18 wrote, and the lines that differ are counted."""

    name = "aptest"
    package = "apphot"
    description = "Run the apphot package on IRAF's test image and compare with IRAF."
    Params = AptestParams

    def plan(self, params: AptestParams) -> list[Step]:
        return [Step("aptest", f"{params.imname}.fits from apphot$test/fits3.fits",
                     why=YWHY["aptest"]),
                Step("write", str(params.aplogfile or f"{params.imname}.log"),
                     why=YWHY["log"])]

    def execute(self, params: AptestParams) -> TaskResult:
        import shutil

        im = params.imname
        image, log = Path(f"{im}.fits"), Path(params.aplogfile or f"{im}.log")
        if image.exists():
            advice.fail(f"the image {image} already exists", "give another name, or delete it")
        if log.exists():
            advice.fail(f"the log file {log} already exists", "give another log name")
        image.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_DATA / "daotest" / "fits3.fits", image)
        polygons = _DATA / "aptest" / "polygons.dat"
        stdout = ["", "INITIALIZE THE APPHOT PACKAGE", ""]
        parts = ["INITIALIZE THE APPHOT PACKAGE\n\n"]
        for title, text in self._tasks(im, image, polygons):
            stdout.append(title)
            if len(parts) > 1:
                parts.append("\n")
            if "POLYPHOT" in title:
                parts.append(f"{title}\n\nCOPY OF THE POLYGONS FILE\n\n"
                             + polygons.read_text(encoding="utf-8") + "\n" + text)
            else:
                parts.append(f"{title}\n\n{text}")
        parts.append("\nAPPHOT PACKAGE TESTS COMPLETED\n\n")
        stdout += ["", "APPHOT PACKAGE TESTS COMPLETED", ""]
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("".join(parts), encoding="utf-8")

        differ = self._compare("".join(parts), Path(im).name)
        total = sum(differ.values())
        steps = self.plan(params)
        steps[0].measured = {"tasks": len(differ), "lines unlike IRAF's": total}
        warnings = [advice.warn(f"{name}: lines of the log unlike IRAF 2.18's: {n}.",
                                "a last digit can turn on another processor or another numpy; "
                                "anything more is a fault, and worth reporting.")
                    for name, n in differ.items() if n]
        if params.applotfile:
            warnings.append(advice.warn(
                f"no plot file written ({params.applotfile})",
                "radprof --interactive draws each profile in the window"))
        return TaskResult(outputs=[image, log], steps=steps, warnings=warnings, stdout=stdout,
                          data={"differ": differ})

    @staticmethod
    def _tasks(im: str, image: Path, polygons: Path):
        """The title and the file of each of aptest.cl's tasks, with its parameters."""
        from ..core import apphot_text
        from ..core.registry import get_task
        from .daophot import _daofind_params, _iraf_order

        coords = Path(f"{im}.coo.1")
        dpars = dict(fwhmpsf=2.354820, sigma=10.0)
        given = dict(image=str(image), format="iraf", **dpars)

        def named(text: str) -> str:
            # IRAF names the image as it was given, with no .fits.
            name = image.name[:23]
            return text.replace(name, Path(im).name[:23].ljust(len(name)))

        def run(task: str, **kw) -> tuple[str, str]:
            made = Path(f"{im}.{task}.1")
            try:
                own = {**given, **kw, "output": made}
                if task == "qphot":         # which has no datapars to give
                    own = {k: v for k, v in own.items() if k not in dpars}
                get_task(task).run(own)
                return (f"TESTING THE {task.upper()} TASK",
                        named(made.read_text(encoding="utf-8")))
            finally:
                made.unlink(missing_ok=True)

        try:
            get_task("daofind").run(image=str(image), output=coords, threshold=3.0, **dpars)
            t = _iraf_order(coords)
            text = apphot_text.daofind_file(
                _daofind_params(dict(threshold=3.0, **dpars)), Path(im).name,
                zip(*(t[name] for name in ("x", "y", "mag", "sharpness", "sround", "ground",
                                           "id")), strict=True))
            yield "TESTING THE DAOFIND TASK", text
            yield run("center", coords=coords)
            sky = dict(annulus=6.0, dannulus=7.0)
            yield run("fitsky", coords=coords, **sky)
            yield run("qphot", coords=coords, cbox=5.0, apertures=[3.0, 5.0], **sky)
            yield run("phot", coords=coords, apertures=[3.0, 5.0], **sky)
            yield run("wphot", coords=coords, apertures=[3.0, 5.0], weighting="gauss", **sky)
            yield run("polyphot", coords=coords, polygons=polygons, **sky)
            yield run("radprof", coords=coords, apertures=[3.0, 5.0], radius=8.0, step=0.25,
                      order=4, nreject=3, kreject=3.0, **sky)
            yield run("fitpsf", coords=coords, box=7.0)
        finally:
            coords.unlink(missing_ok=True)

    @staticmethod
    def _compare(text: str, im: str) -> dict[str, int]:
        """How many lines of each task's part are not those of IRAF's log. Two
        numbers a part in 100 000 apart are the same one: IRAF's polyphot carries
        the rounding of each place the polygon has been to the next."""
        import itertools

        def same(a, b) -> bool:
            if a == b:
                return True
            if a is None or b is None:
                return False
            one, two = (re.split(r"[\s,]+", line) for line in (a, b))
            return len(one) == len(two) and all(map(alike, one, two))

        def alike(a: str, b: str) -> bool:
            try:
                return math.isclose(float(a), float(b), rel_tol=1e-5)
            except ValueError:
                return a == b.replace("aptest", im)[:23]    # the image and its .coo.1

        def sections(lines):
            out, name = {}, None
            for line in lines:
                if line.startswith("TESTING THE "):
                    name = line.split()[2].lower()
                    out[name] = []
                elif name and not line.startswith(_WHO):
                    out[name].append(line.rstrip())
            return out

        theirs = (_DATA / "aptest" / "aptest.log").read_text(encoding="utf-8")
        ours = sections(text.splitlines())
        return {name: sum(not same(a, b) for a, b in
                          itertools.zip_longest(ours.get(name, []), lines))
                for name, lines in sections(theirs.splitlines()).items()}
