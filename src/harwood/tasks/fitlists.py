"""IRAF's polyfit and surfit: a polynomial through a list of points, and a surface.

From iraf-community 2.18: pkg/utilities. See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult
from .lists import _POSITIONAL, _names, _some
from .protools import _text

WHY = {
    "polyfit": "The coefficients that make the sum of the squares of the residuals smallest. "
               "The second line has the error of each.",
    "uniform": "Every point counts the same, and the errors come from the scatter about the "
               "curve.",
    "instrumental": "A point counts by one over the square of its error, and the errors of "
                    "the coefficients come from those of the points.",
    "statistical": "The error of a point is taken as the square root of y, as in a count of "
                   "photons.",
    "surfit": "A polynomial in x and y through points anywhere in the plane, for what changes "
              "over a field: a focus, a zero point, a distortion.",
    "at": "The surface at other places, inside the limits of the fit.",
    "image": "The surface at a grid of points, with their x and y in the header.",
}


def _numbers(name: str, least: int, most: int) -> tuple[list[list[float]], list[int]]:
    """The numbers of each line, and the lines, from 1, that have not enough. Comments and
    blank lines are neither."""
    from ..core import lists

    rows, bad = [], []
    for k, line in enumerate(_text(name).splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        values = lists.leading(line, most)
        if len(values) < least or lists.INDEF in values:
            bad.append(k)
        else:
            rows.append(values)
    return rows, bad


# ------------------------------------------------------------- polyfit

class PolyfitParams(TaskParams):
    input: list[str] = Field(["STDIN"], description="Text files with x, y and the error of y, "
                                                    "or STDIN; each has its own fit.",
                             json_schema_extra=_POSITIONAL)
    order: int = Field(..., ge=1, le=20, description="The highest power of x: 1 is a line, 2 "
                                                     "a parabola.",
                       json_schema_extra=_POSITIONAL)
    weighting: Literal["uniform", "instrumental", "statistical"] = Field(
        "uniform", description="What a point counts: all the same, 1 / error**2, or 1 / y.")
    verbose: bool = Field(False, description="Write also how good the fit is, and the curve "
                                             "at each point.")
    listdata: bool = Field(False, description="Write only x, the curve, y and the error, for "
                                              "graph.")


@register
class Polyfit(Task[PolyfitParams]):
    """IRAF's polyfit, from pkg/utilities/t_polyfit.x."""

    name = "polyfit"
    package = "utilities"
    description = "Fit a polynomial to a list of points."
    Params = PolyfitParams

    def plan(self, params: PolyfitParams) -> list[Step]:
        return [Step("polyfit", f"{', '.join(params.input)}: order {params.order}",
                     why=WHY["polyfit"]),
                Step("weights", params.weighting, why=WHY[params.weighting])]

    def execute(self, params: PolyfitParams) -> TaskResult:
        from ..core import polyfit

        out, warnings, fits = [], [], {}
        errors = params.weighting == "instrumental"
        for name in _names(params.input):
            rows, bad = _numbers(name, 3 if errors else 2, 3 if errors else 2)
            if errors:
                zero = sum(row[2] == 0.0 for row in rows)
                rows = [row for row in rows if row[2] != 0.0]
                if zero:
                    warnings.append(advice.warn(
                        f"{name}: {zero} points with an error of zero were left out",
                        "give each point its error in the third column, or take --weighting "
                        "uniform"))
            if bad:
                warnings.append(advice.warn(
                    f"{name}: lines without the numbers were left out: {_some(bad)}",
                    "each line has x and y, and with --weighting instrumental the error of y"))
            x, y, sigy = ([row[k] if k < len(row) else 0.0 for row in rows] for k in range(3))
            if len(set(x)) <= params.order:
                advice.fail(f"Not enough data for fit: order={params.order}, "
                            f"items={len(set(x))}",
                            "give a lower order: it needs more points, with different x, than "
                            "the order")
            fit = polyfit.polyfit(x, y, sigy, params.order, params.weighting)
            if len(x) == params.order + 1:
                warnings.append(advice.warn(
                    f"{name}: the curve goes through every point, so nothing is left to say "
                    "how good it is", "give a lower order, or more points"))
            if fit.double:
                warnings.append(advice.note(
                    f"{name}: this fit was done in double precision, for IRAF's single is not "
                    "enough here", "expect other numbers from IRAF; with a large x, take a "
                    "constant from it before the fit"))
            out += polyfit.report(fit, x, y, sigy, params.verbose, params.listdata)
            fits[name] = {"coefficients": fit.a, "errors": fit.sigma, "chisqr": fit.chisqr,
                          "ftest": fit.ftest, "correlation": fit.rmul, "stdev": fit.stdev,
                          "points": len(x)}
        return TaskResult(data={"fits": fits}, stdout=out, warnings=warnings,
                          steps=self.plan(params))


# ------------------------------------------------------------- surfit

class SurfitParams(TaskParams):
    input: str = Field(..., description="A text file with x, y, z and, if there is one, a "
                                        "weight or an error; or STDIN.",
                       json_schema_extra=_POSITIONAL)
    image: str = Field("", description="An image of the surface to write.")
    coordinates: str = Field("", description="A text file with x and y where the surface is "
                                             "wanted.")
    fit: str = Field("STDOUT", description="Where x, y and the surface at --coordinates go, "
                                           "after what is there.")
    function: Literal["chebyshev", "legendre", "polynomial"] = Field(
        "polynomial", description="The kind of surface; the curve is the same, and the "
                                  "coefficients are not.")
    xorder: int = Field(2, ge=1, description="Terms in x: 2 is a plane.")
    yorder: int = Field(2, ge=1, description="Terms in y.")
    xterms: Literal["none", "full", "half"] = Field(
        "full", description="Terms with x and y together: none, all, or those up to the "
                            "highest power.")
    weighting: Literal["uniform", "user", "statistical", "instrumental"] = Field(
        "user", description="What a point counts: the same, the fourth column, 1 / |z|, or "
                            "1 / error**2 with the error in the fourth column.")
    xmin: float | None = Field(None, description="Where the surface begins in x; INDEF is the "
                                                 "first point.")
    xmax: float | None = Field(None, description="Where it ends in x.")
    ymin: float | None = Field(None, description="Where it begins in y.")
    ymax: float | None = Field(None, description="Where it ends in y.")
    zmin: float | None = Field(None, description="The smallest z to use.")
    zmax: float | None = Field(None, description="The largest z to use.")
    ncols: int = Field(100, ge=2, description="Columns of the image.")
    nlines: int = Field(100, ge=2, description="Lines of the image.")


@register
class Surfit(Task[SurfitParams]):
    """IRAF's surfit, from pkg/utilities/t_surfit.x."""

    name = "surfit"
    package = "utilities"
    description = "Fit a surface to points x, y, z."
    Params = SurfitParams

    def plan(self, params: SurfitParams) -> list[Step]:
        steps = [Step("surfit", f"{params.input}: {params.function}, {params.xorder} x "
                                f"{params.yorder}", why=WHY["surfit"])]
        if params.coordinates:
            steps.append(Step("evaluate", params.coordinates, why=WHY["at"]))
        if params.image:
            steps.append(Step("image", f"{params.image} [{params.ncols},{params.nlines}]",
                              why=WHY["image"]))
        return steps

    def execute(self, params: SurfitParams) -> TaskResult:
        import numpy as np

        from ..core import gsurfit, images, polyfit

        g8 = polyfit.g8
        warnings = []
        target = None
        if params.image:
            name = Path(params.image)
            target = name if images.is_fits_name(name) else name.with_name(name.name + ".fits")
            if target.exists():
                advice.fail(f"{target} already exists", "delete it, or give another --image",
                            FileExistsError)
        rows, bad = _numbers(params.input, 3, 4)
        if bad:
            warnings.append(advice.warn(
                f"{params.input}: lines without the numbers were left out: {_some(bad)}",
                "each line has x, y and z, and a weight if there is one"))
        if not rows:
            advice.fail(f"{params.input} has no points", "give lines with x, y and z")
        if params.weighting == "instrumental" and any(len(r) < 4 for r in rows):
            warnings.append(advice.warn(
                "points without an error in the fourth column were given an error of 1",
                "give the error of each z, or take --weighting uniform"))
        data = np.array([row + [1.0] * (4 - len(row)) for row in rows])
        limits, keep = [], np.ones(len(data), dtype=bool)
        for column, low, high in ((0, params.xmin, params.xmax), (1, params.ymin, params.ymax),
                                  (2, params.zmin, params.zmax)):
            values = data[:, column]
            low = float(values.min()) if low is None else low
            high = float(values.max()) if high is None else high
            limits += [low, high]
            keep &= (values >= low) & (values <= high)
        data = data[keep]
        if not len(data):
            advice.fail("no point is inside the limits", "look at --xmin to --zmax: a point "
                        "has to be inside all of them")
        x, y, z, w = data.T.copy()
        if params.weighting == "uniform":
            w[:] = 1.0
        elif params.weighting == "statistical":
            w = 1.0 / np.maximum(1e-20, np.abs(z))
        elif params.weighting == "instrumental":
            w = 1.0 / np.maximum(1e-10, np.abs(w)) ** 2
        try:
            sf = gsurfit.init(params.function, params.xorder, params.yorder,
                              polyfit.XTERMS[params.xterms], *limits[:4])
        except gsurfit.GsurfitError:
            advice.fail("the points, or the limits, have no width in x or in y",
                        "give points that are not on one line, or --xmin, --xmax, --ymin and "
                        "--ymax")
        status = gsurfit.fit(sf, x, y, z, w)
        if status != gsurfit.OK:
            advice.fail(f"{len(x)} points do not decide the {sf.ncoeff} terms of the surface",
                        "give a lower --xorder or --yorder, or --xterms none")
        fitted = gsurfit.vector(sf, x, y)
        chisqr, errors = polyfit.surface_errors(sf, z, w, fitted)
        terms = polyfit.powers(sf)

        out = ["Surface parameters:", f"  function = {params.function}",
               f"  xorder = {params.xorder}", f"  yorder = {params.yorder}",
               f"  xterms = {params.xterms}", f"  weighting = {params.weighting}"]
        out += [f"  {name} = {g8(value)}" for name, value in
                zip(("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"), limits, strict=True)]
        out += ["", "Surface coefficients:", "   x  y    coeff    error"]
        out += [f"  {i:2d} {j:2d} {g8(c)} {g8(e)}"
                for (i, j), c, e in zip(terms, sf.coeff, errors, strict=True)]
        out += ["", "Fitted points:", "  " + " ".join(
            f"{name:>8}" for name in ("x", "y", "z", "fit", "residual", "weight"))]
        out += ["  " + " ".join(g8(v) for v in row)
                for row in zip(x, y, z, fitted, z - fitted, w, strict=True)]
        out += ["", f"  chisqr = {g8(chisqr)}"]

        outputs = []
        if params.coordinates:
            places, _ = _numbers(params.coordinates, 2, 2)
            inside = [(a, b) for a, b in places
                      if limits[0] <= a <= limits[1] and limits[2] <= b <= limits[3]]
            if len(inside) < len(places):
                warnings.append(advice.warn(
                    f"{len(places) - len(inside)} places are outside the limits of the fit",
                    "they were left out; to go past the points, give --xmin, --xmax, --ymin "
                    "and --ymax, and do not trust it far from them"))
            lines = [f"{g8(a)} {g8(b)} {g8(gsurfit.evaluate(sf, a, b))}" for a, b in inside]
            if params.fit in ("", "STDOUT"):
                out += lines
            else:
                with open(params.fit, "a", encoding="utf-8", newline="\n") as file:
                    file.writelines(line + "\n" for line in lines)
                outputs.append(Path(params.fit))
        if target is not None:
            self._image(params, sf, limits, target)
            outputs.append(target)
        return TaskResult(
            data={"coefficients": [{"x": i, "y": j, "coeff": float(c), "error": float(e)}
                                   for (i, j), c, e in zip(terms, sf.coeff, errors,
                                                           strict=True)],
                  "chisqr": chisqr, "points": len(x)},
            outputs=outputs, warnings=warnings, stdout=out, steps=self.plan(params))

    @staticmethod
    def _image(params: SurfitParams, sf, limits: list[float], target: Path) -> None:
        import numpy as np
        from astropy.io import fits

        from ..core import gsurfit

        xmin, xmax, ymin, ymax = limits[:4]
        dx, dy = (xmax - xmin) / (params.ncols - 1), (ymax - ymin) / (params.nlines - 1)
        # The last one may round to past the limit
        x = np.minimum(xmin + dx * np.arange(params.ncols), xmax)
        y = np.minimum(ymin + dy * np.arange(params.nlines), ymax)
        pixels = np.array([gsurfit.vector(sf, x, np.full(params.ncols, v)) for v in y])
        hdu = fits.PrimaryHDU(pixels.astype(np.float32))
        for key, value in (("WCSDIM", 2), ("CTYPE1", "LINEAR"), ("CTYPE2", "LINEAR"),
                           ("CRVAL1", xmin), ("CRVAL2", ymin), ("CRPIX1", 1.0),
                           ("CRPIX2", 1.0), ("CDELT1", dx), ("CDELT2", dy), ("CD1_1", dx),
                           ("CD2_2", dy), ("LTM1_1", 1.0), ("LTM2_2", 1.0),
                           ("WAT0_001", "system=world")):
            hdu.header[key] = value
        hdu.header.add_history(f"surfit: {params.function}, {params.xorder} x "
                               f"{params.yorder}, xterms {params.xterms}, "
                               f"from {Path(params.input).name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        hdu.writeto(target)
