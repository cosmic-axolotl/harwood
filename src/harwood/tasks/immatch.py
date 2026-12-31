"""immatch -- putting two frames of the same field on the same coordinates.

Nothing that compares magnitudes across frames works until this does. On the
1987 M92 frames the telescope moved 0.75 by 1.75 pixels between two exposures
taken minutes apart, and nearly five pixels between the B and V sequences --
enough that a two-pixel matching radius finds almost nothing and quietly
returns the few stars near the pivot.

Three tasks, IRAF's names and IRAF's division of labour:

``xyxymatch``   pair up two coordinate lists
``imcentroid``  measure the shift between frames from the stars themselves
``imalign``     shift the frames so the pixels line up
``imshift``     the shift itself (images.imgeom in IRAF)

imcentroid, imshift and imalign are ports of IRAF's (core.imcentroid,
core.imshift); imalign is IRAF's CL script, which runs the other two.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult, Template

WHY = {
    "read": "Two lists of positions of the same field, taken at different times "
            "or through different filters. Nothing about them says which entry "
            "is which star -- that is the whole problem.",
    "match:tolerance": "Each reference star takes the nearest input star within "
                       "the tolerance, once the input list has been put through "
                       "the transformation given (xin, xmag, xrotation, xref...) "
                       "or solved from the refpoints. Right when the frames are "
                       "already close, or that transformation is known.",
    "match:triangles": "Triangles of stars are described by quantities that "
                       "survive translation, rotation and scale -- the ratio of "
                       "the longest side to the shortest, and the angle between "
                       "them. So the same three stars give the same two numbers "
                       "in any frame however it moved, and matching triangles "
                       "vote for the pairs of stars that made them.",
    "fit": "When either list has more stars than nmatch, the triangles only "
           "matched the first nmatch; a linear transformation x' = a + bx + cy, "
           "y' = d + ex + fy fitted to those pairs carries every input star "
           "onto the reference, and the whole lists are then matched by "
           "tolerance.",
    "write": "The pairs as IRAF writes them -- reference x y, input x y and the "
             "line numbers in both files -- ready for geomap or imalign.",
    "coarse": "Without initial shifts the first star in the list is found with "
              "the big box in every image, and where it lands gives the shift "
              "every other star is looked for with. Put a bright, isolated star "
              "first.",
    "centre": "IRAF's centring: in a box around the nearest pixel, the pixels "
              "above the box's mean, less that mean, are summed into x and y "
              "marginals, and the centre is their first moment. Repeated from "
              "the new nearest pixel until it stops moving.",
    "compare": "The shift of an image is the mean over the stars centred in both "
               "it and the reference of reference minus image -- the shift that "
               "moves it onto the reference. Its error propagates the centring "
               "errors; the internal error is the scatter of the stars about the "
               "mean, and a large one means a wrong star or a field that rotated.",
    "measure": "The shifts are measured from the stars themselves rather than "
               "assumed, because guiding errors, flexure and refraction all move "
               "the field by amounts nobody wrote down.",
    "shift": "Resampling onto the reference grid. A whole-pixel shift moves "
             "values without touching them; a fractional one interpolates, which "
             "mixes neighbouring pixels and correlates the noise -- the sky then "
             "looks quieter than it is and any error estimated from it "
             "afterwards is too small.",
    "trim": "Cut to the region every frame has in common, so no pixel of the "
            "result is missing from some of them -- pulled in by one or two pixels "
            "more for poly3, poly5 and spline3, which reach across the edge.",
    "written": "Each frame records the shift in its HISTORY, and its WCS moves "
               "with the pixels (CRPIX and LTV), as IRAF's does.",
    "geomap": ("A list of positions matched between a reference and an input frame "
              "(xref yref xin yin, as xyxymatch writes them) fitted with the "
              "transformation from one to the other: a shift, scales, a rotation, or "
              "a polynomial surface for each input coordinate. The database record it "
              "writes is what geotran reads to resample the input onto the reference."),
    "geotran": ("Each pixel of the output is the input interpolated where the "
               "transformation sends it: the input is put on the reference frame's "
               "pixels, so the two can be combined or subtracted pixel by pixel. "
               "Interpolation mixes neighbouring pixels and correlates the noise."),
    "geoxytran": ("The transformation geomap fitted, applied to a list of positions "
                 "instead of an image: forward from the reference frame to the input "
                 "one, or backward. The other columns of each line are kept as they "
                 "were."),
    "gregister": ("geotran with the transformation exactly as geomap fitted it: none of "
                 "the shifts, scales or rotations that override the record. IRAF's "
                 "script for registering a list of images on a reference frame."),
    "wcscopy": ("The world coordinate system of a reference image written into others, "
               "as IRAF's MWCS writes it: the target's own WCS cards replaced or "
               "removed, RADECSYS, EQUINOX and MJD-WCS brought along."),
    "wcsxymatch": ("Points matched through the world coordinate systems instead of "
                  "stars: a grid over the reference image (or a list of world "
                  "coordinates), and where each lands in the input image. geomap "
                  "fits the list; geotran then resamples, as wregister does."),
    "skyxymatch": ("wcsxymatch for skies in different celestial systems: each "
                  "reference position is carried into the input's system (FK4, FK5, "
                  "ICRS, apparent, ecliptic, galactic, supergalactic, with their "
                  "equinoxes and epochs) through SLALIB before it is found in the "
                  "input image."),
    "wcsmap": ("IRAF's script: wcsxymatch lays a grid over the reference image and "
              "finds it in each input through the two world coordinate systems, and "
              "geomap fits the transformation to that grid -- a geotran record "
              "without a single star."),
    "wregister": ("wcsmap, then geotran with the record it fitted, then (wcsinherit) "
                 "the reference's WCS copied into the result: the images resampled "
                 "onto the reference's pixels by their world coordinates alone."),
    "skymap": ("IRAF's script: skyxymatch lays a grid over the reference image and "
              "finds it in each input through the two celestial coordinate systems, "
              "whatever they are, and geomap fits the transformation to that grid."),
    "sregister": ("skymap, then geotran with the record it fitted, then (wcsinherit) "
                 "the reference's WCS copied into the result: images in different sky "
                 "systems resampled onto the reference's pixels."),
    "xregister": ("The shift between two frames measured from the frames themselves: "
                 "the reference regions cross-correlated with the input over a window "
                 "of lags, the peak of the correlation centred, the shifts of the "
                 "regions averaged -- no stars to find, no coordinates to match."),
    "psfmatch": ("Frames of different seeing compared pixel by pixel need the same point "
                "spread function: the kernel that turns the input's into the "
                "reference's is the ratio of their Fourier transforms, filtered where "
                "the input has no signal, and the input is convolved with it."),
    "linmatch": ("Frames of one field differ in sky and transparency: reference = bscale "
                "* input + bzero, from statistics of regions of both, a fit of their "
                "pixels, or photometry of the same stars, averaged over the regions "
                "with outliers rejected."),
}


class XyxyMatchParams(TaskParams):
    input: Path = Field(..., description="Coordinate list to match.")
    reference: Path = Field(..., description="Coordinate list to match it against.")
    output: Path = Field(..., description="Matched pairs, as IRAF writes them.")
    tolerance: float = Field(3.0, gt=0, description="Matching tolerance in pixels.")
    refpoints: Path | None = Field(
        None, description="Tie points: a line of up to three reference x y pairs, "
                          "then a line of the same input stars. They give the "
                          "initial transformation, and override the one below.")
    xin: float | None = Field(None, description="X origin of the input list. With "
                              "xmag..xref, the initial transformation; empty is 0.")
    yin: float | None = Field(None, description="Y origin of the input list.")
    xmag: float | None = Field(None, description="X magnification from input to "
                               "reference; empty is 1.")
    ymag: float | None = Field(None, description="Y magnification; empty is 1.")
    xrotation: float | None = Field(None, description="X rotation, degrees; empty is 0.")
    yrotation: float | None = Field(None, description="Y rotation, degrees; empty is 0.")
    xref: float | None = Field(None, description="X origin of the reference list; "
                               "empty is 0. A pure shift is xref - xin.")
    yref: float | None = Field(None, description="Y origin of the reference list.")
    xcolumn: int = Field(1, ge=1, description="Input list column with x.")
    ycolumn: int = Field(2, ge=1, description="Input list column with y.")
    xrcolumn: int = Field(1, ge=1, description="Reference list column with x.")
    yrcolumn: int = Field(2, ge=1, description="Reference list column with y.")
    separation: float = Field(9.0, ge=0, description="Points closer together than "
                              "this, in pixels, are reduced to the first of them.")
    matching: Literal["tolerance", "triangles"] = Field(
        "triangles", description="triangles finds the transformation from the "
                                 "pattern of the stars and needs no prior; tolerance "
                                 "needs the initial transformation to be right "
                                 "already.")
    nmatch: int = Field(30, ge=3, description="Most points of each list the triangles "
                        "are made from (the first ones after sorting in y).")
    ratio: float = Field(10.0, ge=5.0, le=10.0, description="Longest to shortest side "
                         "of the triangles used.")
    nreject: int = Field(10, ge=0, description="Most rejection passes over the "
                         "matched triangles.")
    xformat: str = Field("%13.3f", description="Format of the x columns.")
    yformat: str = Field("%13.3f", description="Format of the y columns.")


@register
class XyxyMatch(Task[XyxyMatchParams]):
    """IRAF's xyxymatch: pair the stars of two coordinate lists, by tolerance
    after a known transformation, or by Groth's triangles with none. The
    output file is IRAF's, line for line."""

    name = "xyxymatch"
    package = "immatch"
    description = "Match two coordinate lists, by tolerance or by triangles."
    Params = XyxyMatchParams

    def plan(self, params: XyxyMatchParams) -> list[Step]:
        how = (f"triangles of up to {params.nmatch} stars, within {params.tolerance:g} px"
               if params.matching == "triangles"
               else f"nearest within {params.tolerance:g} px")
        return [
            Step("read", f"{params.input} against {params.reference}", why=WHY["read"]),
            Step("match", how, why=WHY[f"match:{params.matching}"]),
            Step("write", str(params.output), why=WHY["write"]),
        ]

    def execute(self, params: XyxyMatchParams) -> TaskResult:
        from ..core import xyxymatch as X

        xr, yr, rl = X.read_list(params.reference,
                                 *_named_columns(params.reference, params.xrcolumn,
                                                 params.yrcolumn))
        xi, yi, il = X.read_list(params.input,
                                 *_named_columns(params.input, params.xcolumn,
                                                 params.ycolumn))
        coeff = X.make_coeff(
            *(0.0 if v is None else v for v in (params.xin, params.yin)),
            *(1.0 if v is None else v for v in (params.xmag, params.ymag)),
            *(0.0 if v is None else v for v in (params.xrotation, params.yrotation,
                                                 params.xref, params.yref)))
        ties = _ties(params.refpoints) if params.refpoints else None
        result = X.xyxymatch(xr, yr, xi, yi, tolerance=params.tolerance,
                             matching=params.matching, separation=params.separation,
                             nmatch=params.nmatch, ratio=params.ratio,
                             nreject=params.nreject, coeff=coeff, ties=ties)
        params.output.parent.mkdir(parents=True, exist_ok=True)
        params.output.write_text(X.format_output(
            result, xr, yr, rl, xi, yi, il, str(params.input), str(params.reference),
            params.xformat, params.yformat), encoding="utf-8")

        final = result.matched if result.matched is not None else result.initial
        if result.matched is None and len(result.pairs) >= 3:
            # With both lists within nmatch, IRAF takes the pairs straight from
            # the matched triangles and fits no transformation, and the file
            # says none -- but a summary reporting the initial one, a shift of
            # zero, would be wrong. So the one the pairs imply is reported.
            r = [pair[0] for pair in result.pairs]
            k = [pair[1] for pair in result.pairs]
            fitted = X.tie_coeff(xr[r], yr[r], xi[k], yi[k])
            final = fitted if fitted is not None else final
        xmag, ymag, xrot, yrot = X.geometry(final)
        steps = self.plan(params)
        by_action = {step.action: step for step in steps}
        by_action["read"].measured = {"reference": len(xr) - 1, "input": len(xi) - 1}
        by_action["match"].measured = {"pairs": len(result.pairs)}
        warnings = []
        if not result.pairs:
            warnings.append(advice.warn(
                f"no star matched{': ' + result.message if result.message else ''}",
                "check that the two lists are of the same field; with matching "
                "triangles try a larger tolerance or nmatch, with tolerance give "
                "the transformation (xin, xref...) or refpoints"))
        return TaskResult(
            outputs=[params.output], steps=steps, warnings=warnings,
            data={"pairs": len(result.pairs), "xshift": round(float(final[3]), 4),
                  "yshift": round(float(final[6]), 4), "xmag": round(xmag, 6),
                  "ymag": round(ymag, 6), "xrotation": round(xrot, 4),
                  "yrotation": round(yrot, 4)},
            history=[f"xyxymatch: {len(result.pairs)} pairs by {params.matching}"])


def _ties(path: Path):
    """rg_getreftie: the first line's reference points, the second's input."""
    text = path.read_text(encoding="utf-8")
    lines = [line.split() for line in text.splitlines() if line.split()]
    if len(lines) < 2:
        advice.fail(f"{path} needs two lines: the reference points, then the input ones",
                    "write 'x1 y1 [x2 y2 [x3 y3]]' for the reference stars on the first "
                    "line and the same stars of the input list on the second")

    def points(words):
        values = []
        for word in words[:6]:
            try:
                values.append(float(word))
            except ValueError:
                break
        values = values[:len(values) // 2 * 2]
        return values[0::2], values[1::2]

    return points(lines[0]), points(lines[1])


def _named_columns(path, xcolumn: int, ycolumn: int) -> tuple[int, int]:
    """Which columns hold x and y. IRAF counts them, 1 and 2 unless told; a
    catalogue harwood wrote (ECSV) names them, and daofind's puts its id
    first -- so counting there matched the ids against the x's, quietly. Left
    at 1 and 2, a named file's own x and y are used."""
    from ..core import columns

    if (xcolumn, ycolumn) != (1, 2):
        return xcolumn, ycolumn
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return xcolumn, ycolumn
    shape = columns.layout(text, str(path))
    names = [name.lower() for name in shape.names]
    if shape.format != "ecsv":
        return xcolumn, ycolumn
    for x, y in (("x", "y"), ("xcenter", "ycenter"), ("xcentroid", "ycentroid")):
        if x in names and y in names:
            return names.index(x) + 1, names.index(y) + 1
    return xcolumn, ycolumn


class _CentringParams(TaskParams):
    """imcentroid's parameters, which imalign passes through."""

    shifts: Path | None = Field(
        None,
        description="Initial shifts, one 'x y' line per input image, as reference "
                    "minus image. Without them, the first star in coords is "
                    "centred with the big box in each image to find one.",
    )
    boxsize: int = Field(
        7, ge=1, description="Size of the fine centring box, in pixels; an even "
                             "size is made odd, as IRAF does.")
    bigbox: int = Field(
        11, ge=1, description="Size of the coarse box the first star is found with "
                              "when no shifts are given.")
    negative: bool = Field(False, description="Are the features negative?")
    background: float | None = Field(
        None, description="Background level. Left out, the mean of each box.")
    lower: float | None = Field(None, description="Lower threshold for the data.")
    upper: float | None = Field(None, description="Upper threshold for the data.")
    niterate: int = Field(3, ge=2, description="Maximum number of centring passes.")
    tolerance: int = Field(
        0, ge=0,
        description="Whole pixels the centre may still move between passes and "
                    "count as converged.",
    )
    maxshift: float | None = Field(
        None, gt=0,
        description="Reject a star that lands further than this from where it "
                    "was looked for. Left out, no limit.",
    )
    verbose: bool = Field(True, description="Print every star's centre.")

    def settings(self):
        from ..core.imcentroid import Settings

        return Settings(boxsize=self.boxsize, bigbox=self.bigbox, negative=self.negative,
                        background=self.background, lower=self.lower, upper=self.upper,
                        niterate=self.niterate, tolerance=self.tolerance,
                        maxshift=self.maxshift)


class ImCentroidParams(_CentringParams):
    input: list[str] = Field(..., description="Images to measure. Accepts globs and @lists.")
    reference: str = Field(
        "", description="Image the shifts are measured against. Left out, only "
                        "the centres are measured.")
    coords: Path = Field(
        ..., description="Positions of stars in the reference image, 1-based (x,y).")


def _centre(params, specs):
    """Run imcentroid's arithmetic over the images a task names."""
    from ..core import catalog, images
    from ..core import imcentroid as ic

    table = catalog.read(params.coords)
    xs, ys = catalog.coordinates(table, params.coords)
    coords = list(zip((float(v) for v in xs), (float(v) for v in ys), strict=True))
    shifts = None
    if params.shifts is not None:
        shifts = []
        for line in Path(params.shifts).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and not line.lstrip().startswith("#"):
                shifts.append((float(parts[0]), float(parts[1])))
    frames = [(str(spec), images.read(spec)[0]) for spec in specs]
    reference = None
    if params.reference:
        reference = (str(params.reference), images.read(params.reference)[0])
    return ic.measure(frames, reference, coords, params.settings(), shifts)


def _centring_advice(result) -> list:
    out = []
    for image in [*result.images, *([result.reference] if result.reference else [])]:
        failed = [(j, star.reason) for j, star in enumerate(image.stars, 1)
                  if star.rejected and star.reason]
        if failed:
            listed = ", ".join(f"{j} ({why})" for j, why in failed[:6])
            out.append(advice.note(
                f"{image.name}: {len(failed)} star(s) not used -- {listed}"
                + (" ..." if len(failed) > 6 else ""),
                "a star on blank sky, in a pair or by the edge does not centre; "
                "drop it from the coordinate list or widen --boxsize"))
        for message in image.warnings:
            out.append(advice.warn(message, "check the coordinate list against "
                                            "this image"))
    if result.vignette is not None:
        out.append(advice.warn(
            "#Vignette_Section = [{}:{},{}:{}]: the images are smaller than the "
            "trim section".format(*result.vignette),
            "imalign will not trim them; trim by hand to the vignetted section"))
    return out


@register
class ImCentroid(Task[ImCentroidParams]):
    name = "imcentroid"
    package = "immatch"
    description = "Measure the shift between images from the centroids of stars."
    Params = ImCentroidParams

    def plan(self, params: ImCentroidParams) -> list[Step]:
        from ..core import images

        specs = images.expand(params.input)
        steps = [Step("read", f"{params.coords} and {len(specs)} images", why=WHY["read"])]
        if params.shifts is None:
            steps.append(Step("coarse", f"first star, box {params.bigbox} px",
                              why=WHY["coarse"]))
        steps.append(Step("centre", f"box {params.boxsize} px, up to {params.niterate} "
                                    "passes", why=WHY["centre"]))
        if params.reference:
            steps.append(Step("compare", f"against {params.reference}", why=WHY["compare"]))
        return steps

    def execute(self, params: ImCentroidParams) -> TaskResult:
        from ..core import images
        from ..core import imcentroid as ic

        specs = images.expand(params.input)
        if not specs:
            raise ValueError("No images specified")
        result = _centre(params, specs)
        rows = [{"image": image.name, "xshift": image.xshift, "xerr": image.xerr,
                 "yshift": image.yshift, "yerr": image.yerr, "nstars": image.nstars,
                 "xinternal": image.xinternal, "yinternal": image.yinternal}
                for image in result.images if image.nstars]
        data: dict = {"text": ic.report(result, params.verbose), "shifts": rows}
        if result.trim is not None:
            data["trim"] = "[{}:{},{}:{}]".format(*result.trim)
        return TaskResult(
            data=data, steps=self.plan(params), warnings=_centring_advice(result),
            history=[f"imcentroid: {len(rows)} shifts against {params.reference} "
                     f"from {params.coords}" if params.reference
                     else f"imcentroid: centres from {params.coords}"],
        )


INTERP = Literal["nearest", "linear", "poly3", "poly5", "spline3"]
BOUNDARY = Literal["nearest", "constant", "reflect", "wrap"]


def _shift_header(header, xshift: float, yshift: float) -> None:
    """mw_shift: the logical system moves with the pixels."""
    import numpy as np

    for axis, value in ((1, xshift), (2, yshift)):
        value = float(np.float32(value))
        if f"CRPIX{axis}" in header:
            header[f"CRPIX{axis}"] = header[f"CRPIX{axis}"] + value
        header[f"LTV{axis}"] = header.get(f"LTV{axis}", 0.0) + value


def _cut_header(header, x1: int, y1: int) -> None:
    """What reading a section does to the WCS: the origin moves to (x1, y1)."""
    for axis, first in ((1, x1), (2, y1)):
        if f"CRPIX{axis}" in header:
            header[f"CRPIX{axis}"] = header[f"CRPIX{axis}"] - (first - 1)
        header[f"LTV{axis}"] = header.get(f"LTV{axis}", 0.0) - (first - 1)


class ImShiftParams(TaskParams):
    input: list[str] = Field(..., description="Images to shift. Accepts globs and @lists.")
    output: str = Field(
        "", description="Output images: a name, a list, a %old%new% template or a "
                        "directory. Left out, this run's own directory.")
    xshift: float | None = Field(None, description="Shift in x, pixels; positive "
                                                   "moves the image to +x.")
    yshift: float | None = Field(None, description="Shift in y, pixels.")
    shifts_file: Path | None = Field(
        None, description="One 'x y' line per input image, instead of xshift/yshift.")
    interp_type: str = Field(
        "linear", description="Interpolant for a fractional shift: nearest, linear, "
                              "poly3, poly5, spline3, sinc (31 points; sinc21 for 21), "
                              "lsinc, or drizzle (drizzle[0.5] for a pixel fraction). A "
                              "whole-pixel shift copies the pixels whatever this is.")

    @field_validator("interp_type")
    @classmethod
    def _known_interpolant(cls, value: str) -> str:
        from ..core import imshift

        if imshift.parse_interp(value)[0] not in imshift.INTERPOLANTS:
            raise ValueError(f"'{value}' is not an interpolant: use one of "
                             + ", ".join(imshift.INTERPOLANTS)
                             + ", or sinc21, lsinc21, drizzle[0.5]")
        return value
    boundary_type: BOUNDARY = Field(
        "nearest", description="How the image is extended past its edges.")
    constant: float = Field(0.0, description="Value for boundary_type=constant.")


@register
class ImShift(Task[ImShiftParams]):
    name = "imshift"
    package = "imgeom"
    description = "Shift images by a fraction of a pixel or more."
    Params = ImShiftParams

    def plan(self, params: ImShiftParams) -> list[Step]:
        source = (f"from {params.shifts_file}" if params.shifts_file
                  else f"{params.xshift} {params.yshift}")
        return [Step("shift", f"{source}, {params.interp_type}, boundary "
                              f"{params.boundary_type}", why=WHY["shift"]),
                Step("write", params.output or "this run's directory", why=WHY["written"])]

    def execute(self, params: ImShiftParams) -> TaskResult:
        from ..core import images

        specs = images.expand(params.input)
        if params.shifts_file is not None:
            pairs = []
            for line in params.shifts_file.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                try:
                    pairs.append((float(parts[0]), float(parts[1])))
                except (IndexError, ValueError):
                    continue
            pairs = pairs[:len(specs)]
            if len(pairs) != len(specs):
                raise ValueError("The number of input images and shifts are not the same.")
        elif params.xshift is None or params.yshift is None:
            raise ValueError("give --xshift and --yshift, or --shifts-file")
        else:
            pairs = [(params.xshift, params.yshift)] * len(specs)
        destinations = images.outputs_for(specs, params.output)
        outputs, history = _shift_all(specs, destinations, pairs, params.interp_type,
                                      params.boundary_type, params.constant, "imshift")
        return TaskResult(outputs=outputs, history=history, steps=self.plan(params),
                          warnings=_fractional_warning(pairs, params.interp_type))


def _shift_all(specs, destinations, pairs, interp, boundary, constant, task,
               section=None):
    import numpy as np
    from astropy.io import fits

    from ..core import images, provenance
    from ..core.imshift import shift

    outputs, history = [], []
    for spec, destination, (dx, dy) in zip(specs, destinations, pairs, strict=True):
        data, header = images.read(spec)
        moved = shift(data, dx, dy, interp, boundary, constant)
        _shift_header(header, dx, dy)
        line = f"{task}: shifted by {dx:+.3f} {dy:+.3f} px, {interp}"
        if section is not None:
            x1, x2, y1, y2 = section
            moved = moved[y1 - 1:y2, x1 - 1:x2]
            _cut_header(header, x1, y1)
            line += f", trimmed to [{x1}:{x2},{y1}:{y2}]"
        provenance.stamp_header(header, [line])
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fits.PrimaryHDU(np.asarray(moved, dtype=np.float32), header).writeto(
            destination, overwrite=True)
        outputs.append(destination)
        history.append(line)
    return outputs, history


def _fractional_warning(pairs, interp) -> list:
    fractional = [p for p in pairs if p[0] != int(p[0]) or p[1] != int(p[1])]
    if not fractional or interp == "nearest":
        return []
    return [advice.warn(
        f"{len(fractional)} of {len(pairs)} shifts were fractional, so {interp} "
        "interpolation mixed neighbouring pixels. That correlates the noise: the "
        "sky looks quieter than it is, and any error estimated from it afterwards "
        "will be too small.",
        "measure photometry on the unaligned frames and shift the coordinates "
        "instead, or use --interp-type nearest if the alignment only has to be "
        "good to a pixel.")]


class ImAlignParams(_CentringParams):
    input: list[str] = Field(..., description="Images to align. Accepts globs and @lists.")
    reference: str = Field(..., description="Image everything is aligned to.")
    coords: Path = Field(
        ..., description="Positions of stars in the reference image, 1-based (x,y).")
    output: str = Field(
        "", description="Output images: a list, a %old%new% template or a "
                        "directory. Left out, this run's own directory.")
    shiftimages: bool = Field(True, description="Shift the images? Without it only "
                                                "the shifts are measured.")
    interp_type: INTERP = Field("linear", description="Interpolant for the shift.")
    boundary_type: BOUNDARY = Field("nearest", description="Boundary extension.")
    constant: float = Field(0.0, description="Value for boundary_type=constant.")
    trimimages: bool = Field(
        True, description="Trim the shifted images to the section all of them cover.")


@register
class ImAlign(Task[ImAlignParams]):
    name = "imalign"
    package = "immatch"
    description = "Register images by the centroids of stars, shift and trim them."
    Params = ImAlignParams

    def plan(self, params: ImAlignParams) -> list[Step]:
        from ..core import images

        specs = images.expand(params.input)
        steps = [Step("measure", f"imcentroid of {len(specs)} images against "
                                 f"{params.reference}, box {params.boxsize} px",
                      why=WHY["measure"])]
        if params.shiftimages:
            steps.append(Step("shift", f"imshift, {params.interp_type}, boundary "
                                       f"{params.boundary_type}", why=WHY["shift"]))
            if params.trimimages:
                steps.append(Step("trim", "to #Trim_Section", why=WHY["trim"]))
            steps.append(Step("write", params.output or "this run's directory",
                              why=WHY["written"]))
        return steps

    def execute(self, params: ImAlignParams) -> TaskResult:
        from ..core import images
        from ..core import imcentroid as ic

        specs = images.expand(params.input)
        destinations = images.outputs_for(specs, params.output)
        result = _centre(params, specs)
        warnings = _centring_advice(result)
        data: dict = {"text": ic.report(result, params.verbose)}
        steps = self.plan(params)
        if not params.shiftimages:
            return TaskResult(data=data, steps=steps, warnings=warnings)

        missing = [image.name for image in result.images if not image.nstars]
        if all(image.nstars == 0 for image in result.images):
            raise RuntimeError("No shifts were calculated.")
        if missing:
            raise RuntimeError(
                f"no star was centred in both {', '.join(missing)} and the reference, "
                "so there is no shift for them; imalign would stop here too")
        # imalign reads the shifts back from imcentroid's printed table, so
        # what it applies is rounded to a thousandth of a pixel.
        pairs = [(round(image.xshift, 3), round(image.yshift, 3))
                 for image in result.images]

        section = None
        if params.trimimages:
            section, why = _trim_section(result, params.interp_type)
            if section is None:
                warnings.append(advice.note(why, "trim the outputs by hand with "
                                                 "imcopy and a section"))
            else:
                data["trim"] = "[{}:{},{}:{}]".format(*section)
        outputs, history = _shift_all(specs, destinations, pairs, params.interp_type,
                                      params.boundary_type, params.constant, "imalign",
                                      section)
        warnings += _fractional_warning(pairs, params.interp_type)
        data["shifts"] = [{"image": str(spec), "xshift": x, "yshift": y}
                          for spec, (x, y) in zip(specs, pairs, strict=True)]
        return TaskResult(outputs=outputs, history=history, steps=steps,
                          warnings=warnings, data=data)


def _trim_section(result, interp):
    """imalign.cl: the trim section, pulled in where the interpolant reached
    across the boundary."""
    if result.vignette is not None:
        return None, "Images not trimmed ! Vignetting is present."
    if result.trim is None:
        return None, "Images not trimmed ! Trim section is undefined."
    x1, x2, y1, y2 = result.trim
    grow = {"poly3": 1, "poly5": 2, "spline3": 2}.get(interp, 0)
    x1, x2, y1, y2 = x1 + grow, x2 - grow, y1 + grow, y2 - grow
    if 1 <= x1 <= x2 and 1 <= y1 <= y2:
        return (x1, x2, y1, y2), ""
    return None, "Images not trimmed !  No overlap region."


# ----------------------------------------------------------------------------- geomap


class GeomapParams(TaskParams):
    input: list[Path] = Field(..., description="The coordinate lists: xref yref xin yin "
                              "on each line.")
    database: Path = Field(..., description="The database file the transformations are "
                           "appended to.", json_schema_extra={"positional": True})
    xmin: float | None = Field(None, description="Lowest x reference coordinate fitted. "
                               "Empty is IRAF's INDEF: the list's own.")
    xmax: float | None = Field(None, description="Highest x reference coordinate fitted.")
    ymin: float | None = Field(None, description="Lowest y reference coordinate fitted.")
    ymax: float | None = Field(None, description="Highest y reference coordinate fitted.")
    transforms: list[str] = Field(default_factory=list, description="The names of the "
                                  "records, one per list. Empty, each list's file name.")
    results: list[Path] = Field(default_factory=list, description="Results files: one "
                                "for all the lists, or one per list.")
    fitgeometry: Literal["shift", "xyscale", "rotate", "rscale", "rxyscale", "general"] = \
        Field("general", description="What is fitted: a shift; x and y scales; a rotation; "
                                     "a rotation and one scale; a rotation and two scales; "
                                     "or general polynomial surfaces.")
    function: Literal["chebyshev", "legendre", "polynomial"] = Field(
        "polynomial", description="The surfaces' functions.")
    xxorder: int = Field(2, ge=2, description="Order of the x fit in x.")
    xyorder: int = Field(2, ge=2, description="Order of the x fit in y.")
    xxterms: Literal["none", "half", "full"] = Field("half", description="Cross terms of "
                                                     "the x fit.")
    yxorder: int = Field(2, ge=2, description="Order of the y fit in x.")
    yyorder: int = Field(2, ge=2, description="Order of the y fit in y.")
    yxterms: Literal["none", "half", "full"] = Field("half", description="Cross terms of "
                                                     "the y fit.")
    maxiter: int = Field(0, ge=0, description="Rejection iterations.")
    reject: float | None = Field(3.0, gt=0, description="Rejection limit, in sigma.")
    calctype: Literal["real", "double"] = Field("real", description="Precision of the "
                                                "fit, as IRAF's.")
    verbose: bool = Field(True, description="Print the fit of each list.")


@register
class Geomap(Task[GeomapParams]):
    """IRAF's geomap: the transformation between two frames fitted to matched
    positions, written as IRAF's database record for geotran, with IRAF's
    messages and results file."""

    name = "geomap"
    package = "immatch"
    description = "Fit the transformation between two frames from matched positions."
    Params = GeomapParams

    def plan(self, params: GeomapParams) -> list[Step]:
        return [Step("geomap", f"{len(params.input)} list(s) -> {params.database}",
                     why=WHY["geomap"])]

    def execute(self, params: GeomapParams) -> TaskResult:
        from ..core import geomap as G

        nfiles = len(params.input)
        if params.transforms and len(params.transforms) != nfiles:
            advice.fail("The number of records is not equal to the number of input files",
                        "give one transform name per list, or none")
        if len(params.results) > 1 and len(params.results) != nfiles:
            advice.fail("Error: there are too few results files",
                        "give one results file for all the lists, or one per list")
        for path in params.input:
            if not Path(path).exists():
                advice.fail(f"no coordinate list {path}", "check the name")
        say: list[str] = []
        outputs: list[Path] = []
        fits = []
        res_text: dict[Path, str] = {}
        database = []
        for n, path in enumerate(params.input):
            res = (params.results[n] if len(params.results) == nfiles
                   else params.results[0] if params.results else None)
            fit = G.Fit(geometry=G.GEOMETRIES.index(params.fitgeometry) + 1,
                        function=params.function, xxorder=params.xxorder,
                        xyorder=params.xyorder, xxterms=params.xxterms,
                        yxorder=params.yxorder, yyorder=params.yyorder,
                        yxterms=params.yxterms, maxiter=params.maxiter,
                        reject=params.reject, real=params.calctype == "real",
                        record=params.transforms[n] if params.transforms else str(path))
            out = []
            rout = []
            out.append(f"\nCoordinate list: {path}  Transform: {fit.record}\n")
            out.append(f"    Results file: {res if res is not None else ''}\n")
            if res is not None:
                rout.append(f"\n# Coordinate list: {path}  Transform: {fit.record}\n")
                rout.append(f"#     Results file: {res}\n")
            try:
                result = G.map_list(fit, G.read_path(path), params.xmin, params.xmax,
                                    params.ymin, params.ymax)
            except G.GeomapError as err:
                if "no data in range" in str(err):
                    out.append(f"Coordinate list: {path} has no data in range.\n")
                else:
                    out.append("Coordinate mapping status\n    ")
                    out.append(f"Error fitting coordinate list: {path}\n\t{err}\n")
                    if res is not None:
                        rout.append("# Coordinate mapping status\n#     ")
                        rout.append(f"# Error fitting coordinate list: {path}\n#     {err}\n")
                if params.verbose:
                    say.append("".join(out))
                if res is not None:
                    res_text[res] = res_text.get(res, "") + "".join(rout)
                continue
            xr, yr = G.rms(fit)
            out.append(f"Coordinate mapping status\n    {fit.xmsg}  {fit.ymsg}\n")
            out.append(f"    Xin and Yin fit rms: {_g7(xr)}  {_g7(yr)}\n")
            out.append(G.show(fit, comment=False))
            if res is not None:
                rout.append(f"# Coordinate mapping status\n#     {fit.xmsg}  {fit.ymsg}\n")
                rout.append(f"#     Xin and Yin fit rms: {_g7(xr)}  {_g7(yr)}\n")
                rout.append(G.show(fit, comment=True))
                rout.append(G.listing(fit, result.xref, result.yref, result.xin,
                                      result.yin, result.weights))
                res_text[res] = res_text.get(res, "") + "".join(rout)
            if params.verbose:
                say.append("".join(out))
            database.append(G.record(fit))
            fits.append({"list": str(path), "record": fit.record,
                         "xrms": xr, "yrms": yr, "rejected": len(fit.rejected)})
        if database:
            params.database.parent.mkdir(parents=True, exist_ok=True)
            with open(params.database, "a", encoding="utf-8") as f:
                f.write("".join(database))
            outputs.append(params.database)
        for path, text in res_text.items():
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(text, encoding="utf-8")
            outputs.append(Path(path))
        steps = self.plan(params)
        if fits:
            steps[0].measured = {"rms": ", ".join(f"{f['xrms']:.4g} {f['yrms']:.4g}"
                                                  for f in fits)}
        return TaskResult(outputs=outputs, steps=steps, data={"fits": fits},
                          stdout=["".join(say).rstrip("\n")] if say else [])


def _g7(value: float) -> str:
    from ..core import iraffmt

    return iraffmt.printf(float(value), "g", 7)


# ----------------------------------------------------------------------------- geotran


class GeotranParams(TaskParams):
    input: list[str] = Field(..., description="Images to transform.")
    output: Template = Field(..., description="Where to write: one name per input, a "
                             "directory, or a template like '%m%tr%'.")
    database: str = Field("", description="geomap's database. Empty: the transformation "
                          "comes from xmag, xrotation, xshift... alone.")
    transforms: list[str] = Field(default_factory=list, description="The records: one "
                                  "for all the images, or one per image.")
    geometry: Literal["linear", "geometric"] = Field(
        "geometric", description="linear: only the shift, scales and rotations; "
                                 "geometric: with the distortion surface too.")
    xin: float | None = Field(None, description="x of the input pixel xout, yout goes to.")
    yin: float | None = Field(None, description="y of the input pixel xout, yout goes to.")
    xshift: float | None = Field(None, description="x shift, overriding the record's.")
    yshift: float | None = Field(None, description="y shift, overriding the record's.")
    xout: float | None = Field(None, description="x of the output origin, reference units.")
    yout: float | None = Field(None, description="y of the output origin, reference units.")
    xmag: float | None = Field(None, description="x scale of the input, pixels per "
                               "reference unit, overriding the record's.")
    ymag: float | None = Field(None, description="y scale of the input.")
    xrotation: float | None = Field(None, description="Rotation of the x axis, degrees.")
    yrotation: float | None = Field(None, description="Rotation of the y axis, degrees.")
    xmin: float | None = Field(None, description="Lowest x of the output, reference units. "
                               "Empty: the record's.")
    xmax: float | None = Field(None, description="Highest x of the output.")
    ymin: float | None = Field(None, description="Lowest y of the output.")
    ymax: float | None = Field(None, description="Highest y of the output.")
    xscale: float | None = Field(1.0, ge=0, description="Reference units per output pixel "
                                 "in x. Empty: from ncols.")
    yscale: float | None = Field(1.0, ge=0, description="Reference units per output pixel "
                                 "in y. Empty: from nlines.")
    ncols: int | None = Field(None, ge=1, description="Output columns, when xscale is empty.")
    nlines: int | None = Field(None, ge=1, description="Output lines, when yscale is empty.")
    xsample: float = Field(1.0, ge=1, description="Evaluate the surfaces every xsample "
                           "pixels, interpolating between.")
    ysample: float = Field(1.0, ge=1, description="The same in y.")
    interpolant: str = Field("linear", description="nearest, linear, poly3, poly5, spline3.")
    boundary: Literal["nearest", "constant", "reflect", "wrap"] = Field(
        "nearest", description="How the input is extended past its edges.")
    constant: float = Field(0.0, description="Value for boundary=constant.")
    fluxconserve: bool = Field(True, description="Multiply by the pixel area, so flux is "
                               "kept.")
    nxblock: int = Field(512, ge=1, description="Columns of output done at a time.")
    nyblock: int = Field(512, ge=1, description="Lines of output done at a time.")
    verbose: bool = Field(True, description="Say what is transformed.")


@register
class Geotran(Task[GeotranParams]):
    """IRAF's geotran: images resampled through geomap's transformation, the
    output geometry, interpolation, blocks and WCS as IRAF's."""

    name = "geotran"
    package = "immatch"
    description = "Resample images through the transformation geomap fitted."
    Params = GeotranParams

    def plan(self, params: GeotranParams) -> list[Step]:
        how = (f"{params.database}, {params.geometry}" if params.database
               else "from xmag, xrotation, xshift")
        return [Step("geotran", f"{len(params.input)} image(s), {how}, {params.interpolant}",
                     why=WHY["geotran"])]

    def execute(self, params: GeotranParams) -> TaskResult:
        from astropy.io import fits

        from ..core import geotran as G
        from ..core import images, provenance

        specs = images.expand(params.input)
        try:
            destinations = images.outputs_for(specs, params.output)
        except ValueError:
            advice.fail("Input and output lists not the same length.",
                        "give one output image per input")
        if params.database and len(params.transforms) > 1 \
                and len(params.transforms) != len(specs):
            advice.fail("Transform and input lists not the same length.",
                        "give one record for all the images, or one per image")
        if params.database and not params.transforms:
            advice.fail("no transform named", "give the record geomap wrote: its "
                        "coordinate list's name, unless transforms was set there")
        say = [""] if params.verbose else []
        outputs, history, warnings = [], [], []
        record = None
        names = (list(params.input) if len(params.input) == len(specs)
                 else [str(getattr(sp, "path", sp)) for sp in specs])
        for n, (spec, dst) in enumerate(zip(specs, destinations, strict=True)):
            src, dst = names[n], str(dst)
            if params.verbose:
                say.append(f"Transforming image {src} to image {dst}")
            data, header = images.read(spec)
            pixtype = images.iraf_type(header)
            if data.ndim != 2:
                advice.fail(f"{src} is not two-dimensional",
                            "harwood's geotran resamples images, not spectra")
            geo = G.Geo(geomode=params.geometry if params.database else None,
                        ncols=params.ncols, nlines=params.nlines, xmin=params.xmin,
                        xmax=params.xmax, ymin=params.ymin, ymax=params.ymax,
                        xscale=params.xscale, yscale=params.yscale, xin=params.xin,
                        yin=params.yin, xshift=params.xshift, yshift=params.yshift,
                        xout=params.xout, yout=params.yout, xmag=params.xmag,
                        ymag=params.ymag, xrotation=params.xrotation,
                        yrotation=params.yrotation, interpolant=params.interpolant,
                        boundary=params.boundary, constant=params.constant,
                        fluxconserve=params.fluxconserve, xsample=params.xsample,
                        ysample=params.ysample)
            nl, nc = data.shape
            try:
                if params.database:
                    if n < len(params.transforms):
                        record = params.transforms[n]
                    s = G.from_database(geo, params.database, record, nc, nl)
                    if params.verbose:
                        say.append(f"    Using transform {record} in database "
                                   f"{params.database}")
                else:
                    s = G.from_parameters(geo, nc, nl)
                    if params.verbose:
                        say.append(G.message(s))
                if params.xsample > 1.0 or params.ysample > 1.0:
                    out = G.transform_sampled(data, geo, s, params.nxblock,
                                              params.nyblock)
                else:
                    out = G.transform(data, geo, s, params.nxblock, params.nyblock)
            except (G.GeotranError, ValueError) as err:
                advice.fail(f"{src}: {err}", "check the database, the record and the "
                            "output geometry")
            if not G.touches(geo, s, nc, nl):
                warnings.append(advice.warn(
                    f"{dst}: no part of {src} falls in it. What it holds is the edge of the "
                    f"input repeated, or the constant, by --boundary {params.boundary}.",
                    "check that the two images show the same piece of sky, and the equinox "
                    "and system of their coordinates"))
            header = header.copy()
            G.update_header(header, geo, s)
            line = (f"{self.name}: {src} -> {dst}, "
                    + (f"{record} in {params.database}" if params.database
                       else "xmag/xrotation/xshift")
                    + f", {params.interpolant}")
            provenance.stamp_header(header, [line])
            for key in ("BSCALE", "BZERO"):
                header.remove(key, ignore_missing=True)
            path = Path(dst if Path(dst).suffix else f"{dst}.fits")
            path.parent.mkdir(parents=True, exist_ok=True)
            fits.PrimaryHDU(images.as_type(out, self.written(pixtype, params)),
                            header).writeto(path, overwrite=True)
            outputs.append(path)
            history.append(line)
        return TaskResult(outputs=outputs, history=history, steps=self.plan(params),
                          stdout=["\n".join(say)] if say else [], warnings=warnings)

    @staticmethod
    def written(pixtype: str, params) -> str:
        """The output's pixel type, given the input's."""
        return pixtype


# ----------------------------------------------------------------------------- geoxytran


class GeoxytranParams(TaskParams):
    input: list[Path] = Field(..., description="Coordinate files to transform.")
    output: list[str] = Field(default_factory=list, description="Output files: one for "
                              "all the inputs, or one per input. Empty, the standard "
                              "output.")
    database: str = Field("", description="geomap's database. Empty: the transformation "
                          "comes from xmag, xrotation, xshift... alone.")
    transforms: list[str] = Field(default_factory=list, description="The records: one "
                                  "for all the files, or one per file.")
    geometry: Literal["linear", "geometric"] = Field(
        "geometric", description="linear: only the shift, scales and rotations; "
                                 "geometric: with the distortion surface too.")
    direction: Literal["forward", "backward"] = Field(
        "forward", description="forward: reference to input coordinates; backward: the "
                               "inverse, by iteration, always in double precision.")
    xref: float | None = Field(None, description="x origin, reference units.")
    yref: float | None = Field(None, description="y origin, reference units.")
    xmag: float | None = Field(None, description="x scale, output units per reference "
                               "unit.")
    ymag: float | None = Field(None, description="y scale.")
    xrotation: float | None = Field(None, description="Rotation of the x axis, degrees.")
    yrotation: float | None = Field(None, description="Rotation of the y axis, degrees.")
    xout: float | None = Field(None, description="x of the output origin.")
    yout: float | None = Field(None, description="y of the output origin.")
    xshift: float | None = Field(None, description="x shift, output units.")
    yshift: float | None = Field(None, description="y shift, output units.")
    xcolumn: int = Field(1, ge=1, le=100, description="Column of x.")
    ycolumn: int = Field(2, ge=1, le=100, description="Column of y.")
    calctype: Literal["real", "double"] = Field("real", description="Precision going "
                                                "forward; backward is always double.")
    xformat: str = Field("", description="Format of the new x; empty keeps the field's "
                         "width and digits.")
    yformat: str = Field("", description="Format of the new y.")
    min_sigdigits: int = Field(7, description="Fewest significant digits written.")


@register
class Geoxytran(Task[GeoxytranParams]):
    """IRAF's geoxytran: coordinate lists through geomap's transformation,
    each line rewritten as IRAF rewrites it."""

    name = "geoxytran"
    package = "immatch"
    description = "Transform coordinate lists with geomap's transformation."
    Params = GeoxytranParams

    def plan(self, params: GeoxytranParams) -> list[Step]:
        how = (f"{params.database}, {params.geometry}" if params.database
               else "from xmag, xrotation, xshift")
        return [Step("geoxytran", f"{len(params.input)} file(s), {how}, {params.direction}",
                     why=WHY["geoxytran"])]

    def execute(self, params: GeoxytranParams) -> TaskResult:
        from ..core import geoxytran as X
        from ..core.geotran import GeotranError

        n = len(params.input)
        if n == 0:
            advice.fail("The input file list is empty", "name a coordinate file")
        if len(params.output) > 1 and len(params.output) != n:
            advice.fail("Input and output file lists are not the same length",
                        "give one output for all, or one per input")
        if params.database and len(params.transforms) > 1 and len(params.transforms) != n:
            advice.fail("Input file and record lists are not the same length.",
                        "give one record for all the files, or one per file")
        if params.database and not params.transforms:
            advice.fail("no transform named", "give the record geomap wrote: its "
                        "coordinate list's name, unless transforms was set there")
        backward = params.direction == "backward"
        real = params.calctype == "real" and not backward
        p = X.Params(geometry=params.geometry, xref=params.xref, yref=params.yref,
                     xmag=params.xmag, ymag=params.ymag, xrotation=params.xrotation,
                     yrotation=params.yrotation, xout=params.xout, yout=params.yout,
                     xshift=params.xshift, yshift=params.yshift)
        warnings = []

        def make(record):
            try:
                if params.database:
                    return X.from_database(params.database, record, p, real)
                return X.from_parameters(p, real)
            except GeotranError as err:
                advice.fail(f"{record}: {err}", "check the database and the record name")

        tr = make(params.transforms[0] if params.transforms else "")
        texts: list[str] = []
        for k, path in enumerate(params.input):
            if not Path(path).exists():
                advice.fail(f"no coordinate file {path}", "check the name")
            texts.append(X.transform_text(
                Path(path).read_text(encoding="utf-8", errors="replace"), tr, backward,
                params.xcolumn, params.ycolumn, params.xformat, params.yformat,
                params.min_sigdigits, str(path), warn=warnings.append))
            if params.database and len(params.transforms) > 1 and k + 1 < n:
                tr = make(params.transforms[k + 1])
        outputs = []
        stdout = []
        if not params.output:
            stdout = ["".join(texts).rstrip("\n")]
        elif len(params.output) == 1:
            out = Path(params.output[0])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("".join(texts), encoding="utf-8")
            outputs.append(out)
        else:
            for name, text in zip(params.output, texts, strict=True):
                out = Path(name)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(text, encoding="utf-8")
                outputs.append(out)
        return TaskResult(outputs=outputs, steps=self.plan(params), stdout=stdout,
                          warnings=[advice.warn(w, "check that line of the file")
                                    for w in warnings])


# ----------------------------------------------------------------------------- gregister


_OVERRIDES = ("xin", "yin", "xshift", "yshift", "xout", "yout", "xmag", "ymag", "xrotation",
              "yrotation")


def _gregister_params():
    from pydantic import create_model

    fields = {name: (info.annotation, info) for name, info in
              GeotranParams.model_fields.items() if name not in _OVERRIDES}
    model = create_model("GregisterParams", __base__=TaskParams, **fields)
    model.__doc__ = "gregister's parameters: geotran's, but the overrides."
    return model


GregisterParams = _gregister_params()


@register
class Gregister(Task[GregisterParams]):
    """IRAF's gregister script: geotran with xin, xshift, xmag, xrotation... left
    INDEF, so the record is used as geomap wrote it."""

    name = "gregister"
    package = "immatch"
    description = "Register images with geomap's transformation, as fitted."
    Params = GregisterParams

    def plan(self, params) -> list[Step]:
        return [Step("gregister", f"{len(params.input)} image(s), {params.database}, "
                                  f"{params.geometry}, {params.interpolant}",
                     why=WHY["gregister"])]

    def execute(self, params) -> TaskResult:
        values = params.model_dump()
        values.update({name: None for name in _OVERRIDES})
        result = Geotran().execute(GeotranParams(**values))
        result.steps = self.plan(params)
        return result


# ----------------------------------------------------------------------------- wcscopy


class WcscopyParams(TaskParams):
    images: list[str] = Field(..., description="Images to receive the WCS; one that "
                              "does not exist is created, header only.")
    refimages: list[str] = Field(..., description="Reference images: one for all, or "
                                 "one per image.")
    verbose: bool = Field(True, description="Say what is copied.")


def _header_only(path: Path):
    from astropy.io import fits

    # IRAF's NEW_IMAGE: real pixels, no axes. astropy would write BITPIX = 8
    # for an HDU without data, so the header goes to disk as it is.
    h = fits.Header([("SIMPLE", True), ("BITPIX", -32), ("NAXIS", 0)])
    path.parent.mkdir(parents=True, exist_ok=True)
    h.tofile(path)


@register
class Wcscopy(Task[WcscopyParams]):
    """IRAF's wcscopy: mw_openim on the reference, mw_saveim on each image."""

    name = "wcscopy"
    package = "immatch"
    description = "Copy the world coordinate system of a reference image."
    Params = WcscopyParams

    def plan(self, params: WcscopyParams) -> list[Step]:
        return [Step("wcscopy", f"{len(params.images)} image(s) from "
                                f"{', '.join(params.refimages)}", why=WHY["wcscopy"])]

    def execute(self, params: WcscopyParams) -> TaskResult:
        from ..core import images, imwcs

        refs = [str(s.path) + (f"[{s.extension}]" if s.extension is not None else "")
                for s in images.expand(params.refimages)]
        targets = images.expand(params.images)
        if not refs:
            advice.fail("The reference image list is empty.", "name a reference image")
        if len(refs) > 1 and len(refs) != len(targets):
            advice.fail("The number of reference and input images is not the same.",
                        "give one reference for all, or one per image")
        lines: list[str] = []
        warnings = []
        outputs = []
        mwr = ref_header = None
        ref_name = None
        for k, spec in enumerate(targets):
            if k < len(refs):
                ref_name = refs[k]
                ref_header = images.read_header(ref_name)
                try:
                    mwr = imwcs.loadim(ref_header)
                    warnings += [advice.warn(f"{ref_name}: {w}", "check its WCS cards")
                                 for w in mwr.warnings]
                except imwcs.MwcsError:
                    mwr = None
            given = params.images[k] if len(params.images) == len(targets) else str(spec.path)
            if params.verbose:
                shown = params.refimages[min(k, len(params.refimages) - 1)]
                lines.append(f"Copying wcs from image {shown} to image {given}")
            path = Path(spec.path)
            if not path.exists():
                _header_only(path)
            if mwr is None:
                if params.verbose:
                    lines.append(f"\tError: cannot read wcs for reference image {ref_name}")
                continue
            hdul, hdu = images.open_hdu(spec, mode="update")
            try:
                h = hdu.header
                imwcs.saveim(mwr, h)
                _copy_wcs_extras(ref_header, h)
                hdul.flush()
            finally:
                hdul.close()
            outputs.append(path)
        return TaskResult(outputs=outputs, steps=self.plan(params),
                          stdout=["\n".join(lines)] if lines else [], warnings=warnings)


def _copy_wcs_extras(ref, h) -> None:
    """What t_wcscopy adds to mw_saveim: RADECSYS, EQUINOX (from EPOCH when that
    is all there is), MJD-WCS; a keyword the reference lacks is removed."""
    import numpy as np

    from ..core.imwcs import _put

    if "RADECSYS" in ref:
        _put(h, "RADECSYS", str(ref["RADECSYS"]))
    else:
        h.remove("RADECSYS", ignore_missing=True)
    equinox = None
    for key in ("EQUINOX", "EPOCH"):
        if key in ref:
            try:
                equinox = float(np.float32(float(ref[key])))
                break
            except (TypeError, ValueError):
                continue
    if equinox is not None:
        _put(h, "EQUINOX", equinox)
        h.remove("EPOCH", ignore_missing=True)
    else:
        h.remove("EQUINOX", ignore_missing=True)
        h.remove("EPOCH", ignore_missing=True)
    mjd = None
    if "MJD-WCS" in ref:
        try:
            mjd = float(ref["MJD-WCS"])
        except (TypeError, ValueError):
            mjd = None
    if mjd is not None:
        _put(h, "MJD-WCS", mjd)
    else:
        h.remove("MJD-WCS", ignore_missing=True)


# ----------------------------------------------------------------------------- wcsxymatch


class WcsxymatchParams(TaskParams):
    input: list[str] = Field(..., description="Input images.")
    reference: list[str] = Field(..., description="Reference images: one for all, or "
                                 "one per input.")
    output: list[str] = Field(default_factory=list, description="Output coordinate "
                              "files, one per input. Empty, the standard output.")
    coords: str = Field("grid", description="grid, or files of reference world "
                        "coordinates, one per reference image.")
    xmin: float | None = Field(None, description="First logical x of the grid; INDEF, "
                               "column 1.")
    xmax: float | None = Field(None, description="Last logical x; INDEF, the last "
                               "column.")
    ymin: float | None = Field(None, description="First logical y.")
    ymax: float | None = Field(None, description="Last logical y.")
    nx: int = Field(10, ge=1, description="Grid points in x.")
    ny: int = Field(10, ge=1, description="Grid points in y.")
    wcs: Literal["physical", "world"] = Field("world", description="The system the "
                                              "images are matched in.")
    transpose: bool = Field(False, description="Swap the world axes of the input.")
    xcolumn: int = Field(1, ge=1, description="Column of x in the coords files.")
    ycolumn: int = Field(2, ge=1, description="Column of y.")
    xunits: str = Field("", description="hours: x in the coords files is in hours; "
                        "otherwise native.")
    yunits: str = Field("", description="hours: y in hours.")
    xformat: str = Field("%10.3f", description="Format of the logical x; empty, "
                         "min_sigdigits wide.")
    yformat: str = Field("%10.3f", description="Format of the logical y.")
    wxformat: str = Field("", description="Format of the world x; empty, from the WCS.")
    wyformat: str = Field("", description="Format of the world y.")
    min_sigdigits: int = Field(7, description="Significant digits of the default "
                               "formats.")
    verbose: bool = Field(True, description="Say what is matched, when the output is a "
                          "file.")


def _wcsxy_fallback(params, ref, im, npts, rxl, ryl, rxw, ryw, copy_world):
    """The grid over the input image put in place of the reference's logical
    coordinates (and of its world ones, for a grid), when a WCS fails."""
    from ..core import wcsxymatch as W

    gx, gy = W.grid(params.nx, params.ny if len(ref.shape) > 1 else 1, 1.0,
                    float(im.shape[0]), 1.0, float(im.shape[1]) if len(im.shape) > 1 else 1.0)
    for i in range(min(npts, len(gx))):
        rxl[i], ryl[i] = gx[i], gy[i]
    if copy_world:
        rxw[:], ryw[:] = list(rxl), list(ryl)
    return list(rxl), list(ryl)


def _units(text: str) -> bool:
    """strdic against |hours|native|: true for hours."""
    t = text.strip()
    return bool(t) and "hours".startswith(t) and not "native".startswith(t)


@register
class Wcsxymatch(Task[WcsxymatchParams]):
    """IRAF's wcsxymatch, its output and warnings as IRAF writes them."""

    name = "wcsxymatch"
    package = "immatch"
    description = "Match pixel coordinates through the images' world coordinates."
    Params = WcsxymatchParams

    def plan(self, params: WcsxymatchParams) -> list[Step]:
        how = (f"a {params.nx}x{params.ny} grid" if params.coords == "grid"
               else params.coords)
        return [Step("wcsxymatch", f"{len(params.input)} image(s), {how}, {params.wcs}",
                     why=WHY["wcsxymatch"])]

    def execute(self, params: WcsxymatchParams) -> TaskResult:
        from ..core import images
        from ..core import wcsxymatch as W

        inputs, refs = params.input, params.reference
        grid = params.coords == "grid"
        cfiles = [] if grid else [c for c in params.coords.replace(",", " ").split() if c]
        xmin, xmax, ymin, ymax = ((params.xmin, params.xmax, params.ymin, params.ymax)
                                  if grid else (None, None, None, None))
        min_sig = params.min_sigdigits
        xformat = params.xformat or f"%{min_sig + 3}.{min_sig}g"
        yformat = params.yformat or f"%{min_sig + 3}.{min_sig}g"
        if not refs:
            advice.fail("The reference image list is empty.", "name a reference image")
        if len(refs) > 1 and len(refs) != len(inputs):
            advice.fail("The number of reference and input images is not the same.",
                        "give one reference for all, or one per input")
        if params.output and len(params.output) != len(inputs):
            # IRAF stops here too, on the first image: only the standard output
            # takes several images.
            advice.fail("The number of output coords files and input images is not the "
                        "same.", "give one output file per input, or none for the "
                        "standard output")
        if not grid and len(cfiles) != len(refs):
            advice.fail("The number of reference coords files and images are not the "
                        "same", "give one coordinate file per reference image")
        world = params.wcs == "world"
        to_stdout = not params.output
        texts: list[list[str]] = []
        printed: list[str] = []
        out_text: list[str] = []
        ref = None
        rxl = ryl = rxw = ryw = None
        ctr = None
        cname = ""
        for k, name in enumerate(inputs):
            if params.output or not texts:
                out_text = []
                texts.append(out_text)
            if k < len(refs):
                try:
                    ref = W.open_frame(refs[k], images.read_header(refs[k]), "reference")
                except ValueError as err:
                    advice.fail(str(err), "use a 1D or 2D image")
                nd = len(ref.shape)
                lx = ref.shape[0]
                ly = ref.shape[1] if nd > 1 else 1
                x1 = 1.0 if xmin is None else max(1.0, min(xmin, float(lx)))
                x2 = float(lx) if xmax is None else max(1.0, min(xmax, float(lx)))
                y1 = 1.0 if nd == 1 or ymin is None else max(1.0, min(ymin, float(ly)))
                y2 = (1.0 if nd == 1 else float(ly) if ymax is None
                      else max(1.0, min(ymax, float(ly))))
                if not grid:
                    cname = cfiles[k]
                    text = Path(cname).read_text(encoding="utf-8", errors="replace")
                    rxw, ryw = W.read_xy(text, params.xcolumn, params.ycolumn, world,
                                         _units(params.xunits), _units(params.yunits))
                    ctr, rxl, ryl = W.xytoxy(ref.mw, rxw, ryw,
                                             "world" if world else "physical", "logical")
                else:
                    rxl, ryl = W.grid(params.nx, params.ny if nd > 1 else 1, x1, x2, y1, y2)
                    ctr, rxw, ryw = W.xytoxy(ref.mw, rxl, ryl, "logical",
                                             "world" if world else "physical")
            try:
                im = W.open_frame(name, images.read_header(name), "input")
            except ValueError as err:
                advice.fail(str(err), "use a 1D or 2D image")
            if len(im.shape) != len(ref.shape):
                advice.fail("The input image must have same dimensionality as reference "
                            "image", "match a 1D image with a 1D reference")
            npts = len(rxl)
            ofd: list[str] = []
            say: list[str] = []
            # imtgetim at the end of the reference list leaves the name empty:
            # IRAF prints a blank for every input after the first.
            shown = ref.name if k < len(refs) else ""
            head = (f"\n# Reference image: {shown}  Input image: {name}\n"
                    f"# \tCoords: {'grid' if grid else cname}")
            head += "\n" if grid else f" Wcs: {params.wcs}\n"
            ofd.append(head)
            if params.verbose and not to_stdout:
                say.append(head.replace("# ", "").replace("\n#", "\n"))
            rlaxno, laxno = (1, 2), (1, 2)
            wxformat = params.wxformat or W.world_format(ref.mw, im.mw, not world, rlaxno[0],
                                                         laxno[0], min_sig)
            wyformat = params.wyformat or W.world_format(ref.mw, im.mw, not world, rlaxno[1],
                                                         laxno[1], min_sig)

            loud = params.verbose and not to_stdout

            def warn(text, ofd=ofd, say=say, loud=loud):
                ofd.append(f"# \t{text}\n")
                if loud:
                    say.append(f"\t{text}\n")

            # The reference's arrays are changed for good, as in IRAF: the next
            # input with the same reference sees them.
            def fallback(copy_world, im=im, ref=ref, npts=npts, r=(rxl, ryl, rxw, ryw)):
                return _wcsxy_fallback(params, ref, im, npts, *r, copy_world)

            if ref.mw is None:
                warn("Warning: reference image wcs is undefined")
                ixl, iyl = fallback(grid)
            elif ctr is None:
                warn("Warning: Unable to compute reference logical <-> world transform")
                ixl, iyl = fallback(grid)
            elif im.mw is None:
                warn("Warning: input image wcs is undefined")
                ixl, iyl = list(rxl), list(ryl)
            elif not world:
                ct, ixl, iyl = W.xytoxy(im.mw, rxw, ryw, "physical", "logical")
                if ct is None:
                    warn("Warning: Unable to compute image physical -> logical transform")
                    ixl, iyl = fallback(False)
            else:
                ax = W.axstat(ref.mw, im.mw, params.transpose)
                proj = W.axstat(ref.mw, im.mw, False, "wtype")
                if ax == W.AXSWITCHED:
                    ct, ixl, iyl = W.xytoxy(im.mw, ryw, rxw, "world", "logical")
                else:
                    ct, ixl, iyl = W.xytoxy(im.mw, rxw, ryw, "world", "logical")
                if ct is None:
                    ofd.append("# \tWarning: Unable to compute image \t\t\t     world -> "
                               "logical transform\n")
                    if loud:
                        say.append("\tWarning: Unable to compute image world -> logical "
                                   "transform\n")
                    ixl, iyl = fallback(False)
                elif ax == W.AXNOTEQUAL:
                    warn("Warning: Reference and image axtype attributes are different")
                    ixl, iyl = fallback(False)
                elif proj == W.AXNOTEQUAL:
                    warn("Warning: Reference and image wtype attributes are different")
            ofd.append(W.coords_table(rxl, ryl, ixl, iyl, rxw, ryw, xformat, yformat,
                                      wxformat, wyformat))
            out_text.append("".join(ofd))
            printed += say
        outputs = []
        if to_stdout:
            stdout = ["".join(texts[0]).rstrip("\n")] if texts else []
        else:
            stdout = ["".join(printed).rstrip("\n")] if printed else []
            for path, chunks in zip(params.output, texts, strict=False):
                out = Path(path)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text("".join(chunks), encoding="utf-8")
                outputs.append(out)
        return TaskResult(outputs=outputs, steps=self.plan(params), stdout=stdout)


# ------------------------------------------------------------------- skyxymatch


class SkyxymatchParams(TaskParams):
    input: list[str] = Field(..., description="Input images.")
    reference: list[str] = Field(..., description="Reference images: one for all, or "
                                 "one per input.")
    output: list[str] = Field(default_factory=list, description="Output coordinate "
                              "files: one per input, or one for all. Empty, the standard "
                              "output.")
    coords: str = Field("grid", description="grid, or files of reference world "
                        "coordinates, one per reference image.")
    xmin: float | None = Field(None, description="First logical x of the grid; INDEF, "
                               "column 1.")
    xmax: float | None = Field(None, description="Last logical x; INDEF, the last "
                               "column.")
    ymin: float | None = Field(None, description="First logical y.")
    ymax: float | None = Field(None, description="Last logical y.")
    nx: int = Field(10, ge=1, description="Grid points in x.")
    ny: int = Field(10, ge=1, description="Grid points in y.")
    wcs: Literal["physical", "world"] = Field("world", description="The system the "
                                              "images are matched in.")
    xcolumn: int = Field(1, ge=1, description="Column of x in the coords files.")
    ycolumn: int = Field(2, ge=1, description="Column of y.")
    xunits: str = Field("", description="hours: x in the coords files is in hours; "
                        "otherwise native.")
    yunits: str = Field("", description="hours: y in hours.")
    xformat: str = Field("%10.3f", description="Format of the logical x; empty, "
                         "min_sigdigits wide.")
    yformat: str = Field("%10.3f", description="Format of the logical y.")
    rwxformat: str = Field("", description="Format of the reference world x; empty, "
                           "from the WCS.")
    rwyformat: str = Field("", description="Format of the reference world y.")
    wxformat: str = Field("", description="Format of the input world x; empty, from the "
                          "WCS.")
    wyformat: str = Field("", description="Format of the input world y.")
    min_sigdigits: int = Field(7, description="Significant digits of the default "
                               "formats.")
    verbose: bool = Field(True, description="Say what is matched, when the output is a "
                          "file.")


def _sky_format(mw, physical: bool, laxno: int, min_sig: int) -> str:
    """rg_ssetfmt."""
    default = f"%{min_sig + 3}.{min_sig}g"
    if mw is None:
        return default
    if physical:
        return "%10.3f"
    fmt = mw.wcs.gwattrs(laxno, "format")
    if fmt is not None:
        return fmt
    axtype = mw.wcs.gwattrs(laxno, "axtype")
    if axtype is None:
        return default
    if axtype == "ra":
        return "%12.2H"
    if axtype == "dec" or axtype[1:] in ("lon", "lat"):
        return "%11.1h"
    return default


def _sky_table(xref, yref, xin, yin, wxref, wyref, twx, twy, fx, fy, rwx, rwy, wx, wy):
    """rg_swcoords."""
    from ..core.apphot_text import fprintf

    out = ["# \tColumn 1: reference logical x coordinate\n",
           "# \tColumn 2: reference logical y coordinate\n",
           "# \tColumn 3: input logical x coordinate\n",
           "# \tColumn 4: input logical y coordinate\n",
           "# \tColumn 5: reference world x coordinate\n",
           "# \tColumn 6: reference world y coordinate\n",
           "# \tColumn 7: input world x coordinate\n",
           "# \tColumn 8: input world y coordinate\n", "\n"]
    fmt = f"{fx}  {fy}    {fx}  {fy}    {rwx}  {rwy}    {wx}  {wy}\n"
    for row in zip(xref, yref, xin, yin, wxref, wyref, twx, twy, strict=False):
        out.append(fprintf(fmt, *row))
    return "".join(out)


@register
class Skyxymatch(Task[SkyxymatchParams]):
    """IRAF's skyxymatch, its output and warnings as IRAF writes them."""

    name = "skyxymatch"
    package = "immatch"
    description = "Match pixel coordinates through the images' celestial coordinates."
    Params = SkyxymatchParams

    def plan(self, params: SkyxymatchParams) -> list[Step]:
        how = (f"a {params.nx}x{params.ny} grid" if params.coords == "grid"
               else params.coords)
        return [Step("skyxymatch", f"{len(params.input)} image(s), {how}, {params.wcs}",
                     why=WHY["skyxymatch"])]

    def execute(self, params: SkyxymatchParams) -> TaskResult:
        from ..core import images
        from ..core import skywcs as SK
        from ..core import wcsxymatch as W

        inputs, refs = params.input, params.reference
        grid = params.coords == "grid"
        cfiles = [] if grid else [c for c in params.coords.replace(",", " ").split() if c]
        xmin, xmax, ymin, ymax = ((params.xmin, params.xmax, params.ymin, params.ymax)
                                  if grid else (None, None, None, None))
        min_sig = params.min_sigdigits
        xformat = params.xformat or f"%{min_sig + 3}.{min_sig}g"
        yformat = params.yformat or f"%{min_sig + 3}.{min_sig}g"
        if not refs:
            advice.fail("The reference image list is empty.", "name a reference image")
        if len(refs) > 1 and len(refs) != len(inputs):
            advice.fail("The number of reference and input images is not the same.",
                        "give one reference for all, or one per input")
        outs = list(params.output) or ["STDOUT"]
        if len(outs) > 1 and len(outs) != len(inputs):
            advice.fail("The number of output coords files and input images is not the "
                        "same.", "give one output file per input, or one for all")
        if not grid and len(cfiles) != len(refs):
            advice.fail("The number of reference coords files and images are not the "
                        "same", "give one coordinate file per reference image")
        world = params.wcs == "world"
        texts: dict[str, list[str]] = {}
        order: list[str] = []
        printed: list[str] = []
        ref = coor = None
        rstat = SK.ERR
        rxl = ryl = rxw = ryw = None
        ctr = None
        cname = ""
        current = None
        for k, name in enumerate(inputs):
            if k < len(refs):
                try:
                    hr = images.read_header(refs[k])
                    ref = W.open_frame(refs[k], hr, "reference")
                except ValueError as err:
                    advice.fail(str(err), "use a 1D or 2D image")
                rstat, mwr, coor = SK.decim(refs[k], hr, "logical", ref.shape)
                if mwr is not None and mwr.ndim != len(ref.shape):
                    mwr = None
                ref.mw = mwr
                nd = len(ref.shape)
                lx = ref.shape[0]
                ly = ref.shape[1] if nd > 1 else 1
                x1 = 1.0 if xmin is None else max(1.0, min(xmin, float(lx)))
                x2 = float(lx) if xmax is None else max(1.0, min(xmax, float(lx)))
                y1 = 1.0 if nd == 1 or ymin is None else max(1.0, min(ymin, float(ly)))
                y2 = (1.0 if nd == 1 else float(ly) if ymax is None
                      else max(1.0, min(ymax, float(ly))))
                if not grid:
                    cname = cfiles[k]
                    text = Path(cname).read_text(encoding="utf-8", errors="replace")
                    rxw, ryw = W.read_xy(text, params.xcolumn, params.ycolumn, world,
                                         _units(params.xunits), _units(params.yunits))
                    ctr, rxl, ryl = W.xytoxy(ref.mw, rxw, ryw,
                                             "world" if world else "physical", "logical")
                else:
                    rxl, ryl = W.grid(params.nx, params.ny if nd > 1 else 1, x1, x2, y1, y2)
                    ctr, rxw, ryw = W.xytoxy(ref.mw, rxl, ryl, "logical",
                                             "world" if world else "physical")
            try:
                hi = images.read_header(name)
                im = W.open_frame(name, hi, "input")
            except ValueError as err:
                advice.fail(str(err), "use a 1D or 2D image")
            if len(im.shape) != len(ref.shape):
                advice.fail("The input image must have same dimensionality as reference "
                            "image", "match a 1D image with a 1D reference")
            stat, mw, coo = SK.decim(name, hi, "logical", im.shape)
            if mw is not None and mw.ndim != len(im.shape):
                mw = None
            # fntgfnb past the end of the output list keeps the last file open:
            # one output for several inputs is appended to
            if k < len(outs):
                current = outs[k]
                if current not in texts:
                    texts[current] = []
                    order.append(current)
            to_stdout = current == "STDOUT"
            npts = len(rxl)
            ofd: list[str] = []
            say: list[str] = []
            shown = refs[k] if k < len(refs) else ""
            how = (" Wcs: logical\n" if grid else f" Wcs: {params.wcs}\n")
            ofd.append(f"\n# Reference image: {shown}  Input image: {name}\n"
                       f"#     Coords: {'grid' if grid else cname}{how}")
            if rstat == SK.ERR:
                ofd.append("# Error decoding the reference coordinate system\n")
            ofd.append(SK.iiwrite("Refsystem", shown, ref.mw, coor))
            if stat == SK.ERR:
                ofd.append("# Error decoding the input coordinate system\n")
            ofd.append(SK.iiwrite("Insystem", name, mw, coo))
            loud = params.verbose and not to_stdout
            if loud:
                say.append(f"\nReference image: {shown}  Input image: {name}\n"
                           f"    Coords: {'grid' if grid else cname}{how}")
                if rstat == SK.ERR:
                    say.append("Error decoding the rference coordinate system\n")
                say.append(SK.iiwrite("Refsystem", shown, ref.mw, coor, comment=False))
                if stat == SK.ERR:
                    say.append("Error decoding the input coordinate system\n")
                say.append(SK.iiwrite("Insystem", name, mw, coo, comment=False))
                say.append("\n")
            rwx = params.rwxformat or _sky_format(ref.mw, not world, coor.xlax, min_sig)
            twx = params.wxformat or _sky_format(mw, not world, coo.xlax, min_sig)
            rwy = params.rwyformat or _sky_format(ref.mw, not world, coor.ylax, min_sig)
            twy = params.wyformat or _sky_format(mw, not world, coo.ylax, min_sig)

            def warn(text, ofd=ofd, say=say, loud=loud):
                ofd.append(f"# \t{text}\n")
                if loud:
                    say.append(f"\t{text}\n")

            def fallback(copy_world, im=im, ref=ref, npts=npts, r=(rxl, ryl, rxw, ryw)):
                return _wcsxy_fallback(params, ref, im, npts, *r, copy_world)

            trxw, tryw = list(rxw), list(ryw)
            if ref.mw is None or rstat == SK.ERR:
                warn("Warning: error decoding reference image wcs")
                ixl, iyl = fallback(grid)
                trxw, tryw = list(rxl), list(ryl)
            elif ctr is None:
                warn("Warning: Unable to compute reference logical <-> world transform")
                ixl, iyl = fallback(grid)
                trxw, tryw = list(rxl), list(ryl)
            elif mw is None or stat == SK.ERR:
                warn("Warning: error decoding input image wcs")
                ixl, iyl = list(rxl), list(ryl)
            elif not world:
                ct, ixl, iyl = W.xytoxy(mw, rxw, ryw, "physical", "logical")
                if ct is None:
                    warn("Warning: Unable to compute image physical -> logical transform")
                    ixl, iyl = fallback(False)
            else:
                trxw, tryw = SK.lltransform(coor, coo, rxw, ryw)
                same = ((coor.plngax < coor.platax and coo.plngax < coo.platax)
                        or (coor.plngax > coor.platax and coo.plngax > coo.platax))
                if same:
                    ct, ixl, iyl = W.xytoxy(mw, trxw, tryw, "world", "logical")
                else:
                    ct, ixl, iyl = W.xytoxy(mw, tryw, trxw, "world", "logical")
                if ct is None:
                    warn("Warning: Unable to compute image world -> logical transform")
                    ixl, iyl = fallback(False)
            same = ((coor.plngax < coor.platax and coo.plngax < coo.platax)
                    or (coor.plngax > coor.platax and coo.plngax > coo.platax))
            if not same:
                trxw, tryw = tryw, trxw
            ofd.append(_sky_table(rxl, ryl, ixl, iyl, rxw, ryw, trxw, tryw, xformat,
                                  yformat, rwx, rwy, twx, twy))
            texts[current].append("".join(ofd))
            printed += say
        outputs = []
        stdout = []
        if "STDOUT" in texts:
            stdout.append("".join(texts["STDOUT"]).rstrip("\n"))
        if printed:
            stdout.append("".join(printed).rstrip("\n"))
        for path in order:
            if path == "STDOUT":
                continue
            out = Path(path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("".join(texts[path]), encoding="utf-8")
            outputs.append(out)
        return TaskResult(outputs=outputs, steps=self.plan(params), stdout=stdout)


# ------------------------------------------------------------------- wcsmap, wregister


class _GridFitParams(TaskParams):
    """The grid and geomap parameters wcsmap, wregister, skymap and sregister
    share."""

    xmin: float | None = Field(None, description="First logical x of the grid; INDEF, "
                               "column 1.")
    xmax: float | None = Field(None, description="Last logical x; INDEF, the last column.")
    ymin: float | None = Field(None, description="First logical y.")
    ymax: float | None = Field(None, description="Last logical y.")
    nx: int = Field(10, ge=1, description="Grid points in x.")
    ny: int = Field(10, ge=1, description="Grid points in y.")
    wcs: Literal["physical", "world"] = Field("world", description="The system the images "
                                              "are matched in.")
    xformat: str = Field("%10.3f", description="Format of the logical x in the grid "
                         "files.")
    yformat: str = Field("%10.3f", description="Format of the logical y.")
    wxformat: str = Field("", description="Format of the world x; empty, from the WCS.")
    wyformat: str = Field("", description="Format of the world y.")
    fitgeometry: Literal["shift", "xyscale", "rotate", "rscale", "rxyscale", "general"] = \
        Field("general", description="What geomap fits.")
    function: Literal["legendre", "chebyshev", "polynomial"] = Field(
        "polynomial", description="The surfaces geomap fits.")
    xxorder: int = Field(2, ge=2, description="Order of the x fit in x.")
    xyorder: int = Field(2, ge=2, description="Order of the x fit in y.")
    xxterms: Literal["none", "half", "full"] = Field("half", description="Cross terms "
                                                     "of the x fit.")
    yxorder: int = Field(2, ge=2, description="Order of the y fit in x.")
    yyorder: int = Field(2, ge=2, description="Order of the y fit in y.")
    yxterms: Literal["none", "half", "full"] = Field("half", description="Cross terms "
                                                     "of the y fit.")
    reject: float | None = Field(None, gt=0, description="Rejection limit, in sigma "
                                 "(geomap's maxiter stays 0, so it is not used).")
    calctype: Literal["real", "double"] = Field("real", description="Precision of the "
                                                "fit.")
    verbose: bool = Field(True, description="Print geomap's (and geotran's) messages.")


class _WcsGridParams(_GridFitParams):
    transpose: bool = Field(False, description="Swap the world axes of the input.")


class _SkyGridParams(_GridFitParams):
    rwxformat: str = Field("", description="Format of the reference world x in the grid "
                           "files; empty, from the WCS.")
    rwyformat: str = Field("", description="Format of the reference world y.")


class WcsmapParams(_WcsGridParams):
    input: list[str] = Field(..., description="Input images.")
    reference: list[str] = Field(..., description="Reference images: one for all, or "
                                 "one per input.")
    database: Path = Field(..., description="The database geomap writes.")
    transforms: list[str] = Field(default_factory=list, description="Record names; "
                                  "empty, the input image names.")
    results: list[Path] = Field(default_factory=list, description="geomap's results "
                                "files.")


def _mktemp(prefix: str) -> str:
    """mktemp: the prefix, a number and a letter, a name not yet taken."""
    import os

    for letter in "abcdefghijklmnopqrstuvwxyz":
        name = f"{prefix}{os.getpid() % 100000}{letter}"
        if not Path(name).exists():
            return name
    return f"{prefix}{os.getpid()}"


def _claimed(name: str, prefix: str) -> str:
    """The name IRAF's script uses, or a temporary one when it is taken. The empty file is
    made in the same step that looks, so two commands at once in a folder never share it: IRAF
    looks first and writes later, and one could register with the other's transformation."""
    try:
        with open(name, "x", encoding="utf-8"):
            return name
    except FileExistsError:
        return _mktemp(prefix)


def _grid_and_fit(params, inputs, references, database, transforms, results):
    """wcsxymatch (skyxymatch for the sky scripts) into imxymatch.N, geomap
    into the database; the files go."""
    tcoords = _claimed("imxymatch.1", "imxymatch").removesuffix(".1")
    coords = [f"{tcoords}.{i}" for i in range(1, len(inputs) + 1)]
    common = dict(input=inputs, reference=references, output=coords, coords="grid",
                  xmin=params.xmin, xmax=params.xmax, ymin=params.ymin, ymax=params.ymax,
                  nx=params.nx, ny=params.ny, wcs=params.wcs, xcolumn=1, ycolumn=1,
                  xunits="", yunits="", xformat=params.xformat, yformat=params.yformat,
                  wxformat=params.wxformat, wyformat=params.wyformat, min_sigdigits=7,
                  verbose=False)
    try:
        if isinstance(params, _SkyGridParams):
            Skyxymatch().execute(SkyxymatchParams(
                **common, rwxformat=params.rwxformat, rwyformat=params.rwyformat))
        else:
            Wcsxymatch().execute(WcsxymatchParams(**common, transpose=params.transpose))
        return Geomap().execute(GeomapParams(
            input=[Path(c) for c in coords], database=Path(database), xmin=params.xmin,
            xmax=params.xmax, ymin=params.ymin, ymax=params.ymax, transforms=transforms,
            results=results, fitgeometry=params.fitgeometry, function=params.function,
            xxorder=params.xxorder, xyorder=params.xyorder, xxterms=params.xxterms,
            yxorder=params.yxorder, yyorder=params.yyorder, yxterms=params.yxterms,
            reject=params.reject, calctype=params.calctype, verbose=params.verbose))
    finally:
        for c in coords:
            Path(c).unlink(missing_ok=True)


@register
class Wcsmap(Task[WcsmapParams]):
    """IRAF's wcsmap script: wcsxymatch on a grid, then geomap."""

    name = "wcsmap"
    package = "immatch"
    description = "Fit geomap's transformation from the images' world coordinates."
    Params = WcsmapParams

    def plan(self, params: WcsmapParams) -> list[Step]:
        return [Step("wcsmap", f"{len(params.input)} image(s) -> {params.database}, "
                               f"{params.nx}x{params.ny} grid, {params.fitgeometry}",
                     why=WHY["wcsmap"])]

    def execute(self, params: WcsmapParams) -> TaskResult:
        result = _grid_and_fit(params, params.input, params.reference, params.database,
                               params.transforms or list(params.input), params.results)
        result.steps = self.plan(params)
        return result


class _RegisterParams(TaskParams):
    """The image and geotran parameters wregister and sregister share."""

    input: list[str] = Field(..., description="Input images.")
    reference: list[str] = Field(..., description="Reference images: one for all, or "
                                 "one per input.")
    output: Template = Field(..., description="The registered images: one name per "
                             "input, a directory, or a template.")
    geometry: Literal["linear", "geometric"] = Field(
        "geometric", description="geotran: the linear part only, or with the distortion.")
    xsample: float = Field(1.0, ge=1.0, description="geotran's sampling of the surfaces "
                           "in x.")
    ysample: float = Field(1.0, ge=1.0, description="... and in y.")
    interpolant: str = Field("linear", description="geotran's interpolant.")
    boundary: Literal["nearest", "constant", "reflect", "wrap"] = Field(
        "nearest", description="Boundary extension.")
    constant: float = Field(0.0, description="Value for constant boundary extension.")
    fluxconserve: bool = Field(True, description="Multiply by the Jacobian.")
    nxblock: int = Field(512, ge=1, description="Columns per block.")
    nyblock: int = Field(512, ge=1, description="Lines per block.")
    wcsinherit: bool = Field(True, description="Give the outputs the reference's WCS.")


class WregisterParams(_RegisterParams, _WcsGridParams):
    pass


def _register(params, dbname: str) -> TaskResult:
    """wregister.cl and sregister.cl: the grid matched and fitted into a
    temporary database, geotran, then wcscopy when wcsinherit."""
    database = _claimed(dbname, "tmpdb")
    try:
        fit = _grid_and_fit(params, params.input, params.reference, database,
                            list(params.input), [])
        moved = Geotran().execute(GeotranParams(
            input=params.input, output=params.output, database=database,
            transforms=list(params.input), geometry=params.geometry,
            xmin=params.xmin, xmax=params.xmax, ymin=params.ymin, ymax=params.ymax,
            xscale=1.0, yscale=1.0, ncols=None, nlines=None,
            interpolant=params.interpolant, boundary=params.boundary,
            constant=params.constant, fluxconserve=params.fluxconserve,
            xsample=params.xsample, ysample=params.ysample, nxblock=params.nxblock,
            nyblock=params.nyblock, verbose=params.verbose))
    finally:
        Path(database).unlink(missing_ok=True)
    if params.wcsinherit:
        Wcscopy().execute(WcscopyParams(images=[str(p) for p in moved.outputs],
                                        refimages=params.reference, verbose=False))
    moved.stdout = [s for s in (*fit.stdout, *moved.stdout) if s]
    moved.warnings = [*fit.warnings, *moved.warnings]
    return moved


@register
class Wregister(Task[WregisterParams]):
    """IRAF's wregister script: wcsxymatch, geomap, geotran, wcscopy."""

    name = "wregister"
    package = "immatch"
    description = "Register images by their world coordinates."
    Params = WregisterParams

    def plan(self, params: WregisterParams) -> list[Step]:
        return [Step("wregister", f"{len(params.input)} image(s) onto "
                                  f"{', '.join(params.reference)}, {params.interpolant}",
                     why=WHY["wregister"])]

    def execute(self, params: WregisterParams) -> TaskResult:
        moved = _register(params, "wregister.db")
        moved.steps = self.plan(params)
        return moved


# ------------------------------------------------------------------- skymap, sregister


class SkymapParams(_SkyGridParams):
    input: list[str] = Field(..., description="Input images.")
    reference: list[str] = Field(..., description="Reference images: one for all, or "
                                 "one per input.")
    database: Path = Field(..., description="The database geomap writes.")
    transforms: list[str] = Field(default_factory=list, description="Record names; "
                                  "empty, the input image names.")
    results: list[Path] = Field(default_factory=list, description="geomap's results "
                                "files.")


@register
class Skymap(Task[SkymapParams]):
    """IRAF's skymap script: skyxymatch on a grid, then geomap."""

    name = "skymap"
    package = "immatch"
    description = "Fit geomap's transformation from the images' celestial coordinates."
    Params = SkymapParams

    def plan(self, params: SkymapParams) -> list[Step]:
        return [Step("skymap", f"{len(params.input)} image(s) -> {params.database}, "
                               f"{params.nx}x{params.ny} grid, {params.fitgeometry}",
                     why=WHY["skymap"])]

    def execute(self, params: SkymapParams) -> TaskResult:
        result = _grid_and_fit(params, params.input, params.reference, params.database,
                               params.transforms or list(params.input), params.results)
        result.steps = self.plan(params)
        return result


class SregisterParams(_RegisterParams, _SkyGridParams):
    pass


@register
class Sregister(Task[SregisterParams]):
    """IRAF's sregister script: skyxymatch, geomap, geotran, wcscopy."""

    name = "sregister"
    package = "immatch"
    description = "Register images by their celestial coordinates."
    Params = SregisterParams

    def plan(self, params: SregisterParams) -> list[Step]:
        return [Step("sregister", f"{len(params.input)} image(s) onto "
                                  f"{', '.join(params.reference)}, {params.interpolant}",
                     why=WHY["sregister"])]

    def execute(self, params: SregisterParams) -> TaskResult:
        moved = _register(params, "sregister.db")
        moved.steps = self.plan(params)
        return moved


# ------------------------------------------------------------------- xregister


class XregisterParams(TaskParams):
    input: list[str] = Field(..., description="Input images to be registered.")
    reference: list[str] = Field(..., description="Reference images: one for all, or "
                                 "one per input. Not read (give \"\") when correlation "
                                 "is file.")
    regions: str = Field(..., description="Reference image regions: sections such as "
                         "[100:200,50:150], 'grid nx ny', or a file of sections, one file "
                         "per reference image.")
    shifts: Path = Field(..., description="The shifts file: written, or read when "
                         "correlation is file.")
    output: list[str] = Field(default_factory=list, description="Registered images, one "
                              "per input. Empty, the shifts are only measured.")
    databasefmt: bool = Field(True, description="Write the shifts file as an IRAF "
                              "database (one record per image); otherwise one line "
                              "'image xshift yshift' per image.")
    append: bool = Field(False, description="Append to an existing shifts database.")
    records: list[str] = Field(default_factory=list, description="Record names, one per "
                               "input. Empty, the input image names.")
    coords: list[Path] = Field(default_factory=list, description="Reference point files, "
                               "one per reference image: up to three x y pairs of the "
                               "reference, then a line per input of the same points, which "
                               "give the initial shift of each region.")
    xlag: int = Field(0, description="Initial shift in x of the first input.")
    ylag: int = Field(0, description="Initial shift in y of the first input.")
    dxlag: int | None = Field(0, description="Increment of the initial x shift from one "
                              "input to the next. Empty (INDEF): the shift just measured.")
    dylag: int | None = Field(0, description="Increment of the initial y shift.")
    background: Literal["none", "mean", "median", "plane"] = Field(
        "none", description="Background subtracted from each region before correlating.")
    border: int | None = Field(None, description="Width of the border the background is "
                               "fitted to. Empty: the whole region.")
    loreject: float | None = Field(None, description="Low-side k-sigma rejection of the "
                                   "background fit; empty, none.")
    hireject: float | None = Field(None, description="High-side k-sigma rejection.")
    apodize: float = Field(0.0, ge=0.0, le=0.5, description="Fraction of each end of the "
                           "regions tapered by a cosine bell.")
    filter: Literal["none", "laplace"] = Field("none", description="Spatial filter: the "
                                               "Laplacian sharpens the features.")
    correlation: Literal["discrete", "fourier", "difference", "file"] = Field(
        "discrete", description="discrete: the normalized cross-correlation, lag by lag; "
                                "fourier: the same through the FFT; difference: the "
                                "summed absolute differences; file: the shifts read from "
                                "the shifts file.")
    xwindow: int = Field(11, ge=3, description="Width of the window of lags in x (made "
                         "odd).")
    ywindow: int = Field(11, ge=3, description="Width of the window of lags in y.")
    function: Literal["none", "centroid", "sawtooth", "parabola", "mark"] = Field(
        "centroid", description="How the correlation peak is centred: its maximum pixel, "
                                "the centroid of the marginals, a sawtooth convolution, "
                                "or a parabola through the peak. mark is centroid here.")
    xcbox: int = Field(5, ge=3, description="Width in x of the box the peak is centred in.")
    ycbox: int = Field(5, ge=3, description="Width in y of the box.")
    interp_type: str = Field("linear", description="Interpolant of the shift (imshift's: "
                             "nearest, linear, poly3, poly5, spline3, sinc, lsinc, "
                             "drizzle).")
    boundary_type: Literal["constant", "nearest", "reflect", "wrap"] = Field(
        "nearest", description="Boundary extension of the shift.")
    constant: float = Field(0.0, description="Value for constant boundary extension.")
    interactive: bool = Field(False, description="IRAF's cursor mode; not in harwood.")
    verbose: bool = Field(True, description="Print the average shift of each image and "
                          "the overlap.")

    @field_validator("interactive")
    @classmethod
    def _no_cursor(cls, v):
        if v:
            raise ValueError("xregister's interactive mode needs IRAF's image and "
                             "graphics cursors; harwood runs the batch mode only")
        return v


@register
class Xregister(Task[XregisterParams]):
    """IRAF's xregister, batch mode: shifts by cross-correlation, the shifts
    file, and the images shifted."""

    name = "xregister"
    package = "immatch"
    description = "Register images by cross-correlating regions of them."
    Params = XregisterParams

    def plan(self, params: XregisterParams) -> list[Step]:
        how = ("shifts read from " + str(params.shifts) if params.correlation == "file"
               else f"{params.correlation} correlation, {params.function} peak")
        return [Step("xregister", f"{len(params.input)} image(s), {how}",
                     why=WHY["xregister"])]

    def execute(self, params: XregisterParams) -> TaskResult:  # noqa: C901
        import numpy as np
        from astropy.io import fits

        from ..core import images, provenance
        from ..core import xregister as X

        specs = images.expand(params.input)
        names = (list(params.input) if len(params.input) == len(specs)
                 else [str(getattr(sp, "path", sp)) for sp in specs])
        filemode = params.correlation == "file"
        refspecs = [] if filemode else images.expand(params.reference)
        refnames = (list(params.reference) if len(params.reference) == len(refspecs)
                    else [str(getattr(sp, "path", sp)) for sp in refspecs])
        if not filemode:
            if not refspecs:
                advice.fail("The reference image list is empty.",
                            "give a reference image, or correlation=file")
            if len(refspecs) > 1 and len(refspecs) != len(specs):
                advice.fail("The number of reference and input images is not the same.",
                            "give one reference for all the inputs, or one per input")
            if params.coords and len(params.coords) != len(refspecs):
                advice.fail("The number of reference point files and images is not the "
                            "same.", "give one coords file per reference image")
        destinations: list = []
        if params.output:
            try:
                destinations = [str(d) for d in
                                images.outputs_for(specs, ",".join(params.output))]
            except ValueError:
                destinations = []
            if len(destinations) != len(specs):
                advice.fail("The number of input and output images is not the same.",
                            "give one output image per input")
        if params.records and len(params.records) != len(specs):
            advice.fail("Input image and record lists are not the same length.",
                        "give one record name per input image")
        shifts = Path(params.shifts)
        dformat = params.databasefmt
        readback: list[str] = []
        if filemode:
            if not shifts.exists():
                advice.fail(f"Cannot open file ({shifts})",
                            "correlation=file reads the shifts from an existing file")
            if not dformat:
                readback = shifts.read_text(encoding="utf-8", errors="replace").splitlines()
        elif not params.append and shifts.exists():
            advice.fail("The shifts database file already exists",
                        "remove it, name another, or set append")

        xc = X.XC(cfunc=params.correlation, xlag=params.xlag, ylag=params.ylag,
                  dxlag=params.dxlag, dylag=params.dylag, background=params.background,
                  border=params.border, loreject=params.loreject,
                  hireject=params.hireject, apodize=params.apodize, filter=params.filter,
                  xwindow=params.xwindow, ywindow=params.ywindow,
                  pfunc="centroid" if params.function == "mark" else params.function,
                  xcbox=params.xcbox, ycbox=params.ycbox)
        # fntopnb: the regions as a list of files, read only when they are
        # neither a grid nor sections.
        regfiles = [] if filemode or not params.regions.strip() else \
            [str(p) for p in images.split_list(params.regions)]
        coordfiles = [str(p) for p in params.coords]
        say: list[str] = []
        text: list[str] = []
        outputs, history, warnings = [], [], []
        overlap = X.Overlap()
        imr = None
        tfd = None
        try:
            for n, spec in enumerate(specs):
                src = names[n]
                if not filemode:
                    if n < len(refspecs):
                        rdata, _ = images.read(refspecs[n])
                        if rdata.ndim > 2:
                            advice.fail("Reference images must be 1D or 2D")
                        imr = X.Image(rdata, extend=False)
                        xc.refimage = X.cluster_name(refnames[n])
                        xc.regions = X.regions_for(params.regions, regfiles, imr.ncols,
                                                   1 if imr.ndim == 1 else imr.nlines)
                        if not xc.regions:
                            advice.fail("The regions list is empty.",
                                        "give sections, 'grid nx ny', or a regions file")
                        if coordfiles:
                            if tfd is not None:
                                tfd.close()
                            tfd = X.read_reference_points(xc, coordfiles.pop(0))
                else:
                    xc.refimage = "reference"
                data, header = images.read(spec)
                if data.ndim > 2:
                    advice.fail("Input images must be 1D or 2D")
                if imr is not None and data.ndim != imr.ndim:
                    advice.fail("Input images must have same dimensionality as reference "
                                "images")
                im1 = X.Image(data, extend=True)
                xc.image = X.cluster_name(src)
                xc.record = params.records[n] if params.records else src
                if tfd is not None:
                    X.read_image_points(xc, tfd)
                xc.stderr = []
                if filemode:
                    xs = ys = np.float32(0)
                    if dformat:
                        from ..core.geotran import GeotranError, dtgetr, read_record
                        try:
                            rec = read_record(shifts, xc.record)
                            xs, ys = dtgetr(rec, "xshift"), dtgetr(rec, "yshift")
                        except GeotranError:
                            xs = ys = np.float32(0)
                    elif n < len(readback):
                        words = readback[n].split()
                        try:
                            if len(words) >= 3 and words[0] == xc.image:
                                xs, ys = np.float32(float(words[1])), \
                                    np.float32(float(words[2]))
                        except ValueError:
                            xs = ys = np.float32(0)
                    xc.txshift, xc.tyshift = np.float32(xs), np.float32(ys)
                else:
                    from ..core.gsurfit import GsurfitError
                    try:
                        text.append(X.correlate(xc, imr, im1, dformat))
                    except GsurfitError as err:
                        advice.fail(str(err), "background=plane fits a plane, which needs "
                                    "regions of more than one line; use mean or median "
                                    "for spectra")
                for line in xc.stderr:
                    warnings.append(advice.warn(line, "move the region inside both images, "
                                                "or enlarge it beyond the window"))
                if params.verbose:
                    say.append(f"Average shift from {src} to {xc.refimage} is "
                               f"{X._g(xc.txshift)} {X._g(xc.tyshift)} pixels")
                overlap.add(im1.ncols, 1 if im1.ndim == 1 else im1.nlines,
                            xc.txshift, xc.tyshift)
                if destinations:
                    dst = destinations[n]
                    if params.verbose:
                        say.append(f"\tShifting image {src} to image {dst} ...")
                    pixtype = images.iraf_type(header)
                    try:
                        out = X.shift_image(data, xc.txshift, xc.tyshift,
                                            params.interp_type, params.boundary_type,
                                            params.constant)
                    except ValueError as err:
                        advice.fail(f"{src}: {err}", "check the shift measured")
                    header = header.copy()
                    X.shift_wcs(header, xc.txshift, xc.tyshift)
                    line = (f"xregister: {src} -> {dst}, shifted by "
                            f"{X._g(xc.txshift)} {X._g(xc.tyshift)}, {params.interp_type}")
                    provenance.stamp_header(header, [line])
                    for key in ("BSCALE", "BZERO"):
                        header.remove(key, ignore_missing=True)
                    path = Path(dst if Path(dst).suffix else f"{dst}.fits")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    fits.PrimaryHDU(images.as_type(out, pixtype), header).writeto(
                        path, overwrite=True)
                    outputs.append(path)
                    history.append(line)
                xc.indef()
        finally:
            if tfd is not None:
                tfd.close()
            if not filemode and text:
                mode = "a" if (params.append and dformat) else "w"
                with open(shifts, mode, encoding="utf-8") as fd:
                    fd.write("".join(text))
        if params.verbose:
            say += overlap.lines()
        if not filemode:
            outputs.insert(0, shifts)
        return TaskResult(outputs=outputs, history=history, steps=self.plan(params),
                          warnings=warnings, stdout=say or None)


# ------------------------------------------------------------------- psfmatch


class PsfmatchParams(TaskParams):
    input: list[str] = Field(..., description="Input images, to be matched to the "
                             "reference's point spread function.")
    reference: list[str] = Field(..., description="Reference images (convolution image), "
                                 "or reference psf images (psf): one for all, or one per "
                                 "input. Not read (give \"\") when convolution is kernel.")
    psfdata: str = Field(..., description="convolution image: files of x y object "
                         "positions in the reference, one per reference image, or a single "
                         "'x y'; psf: the inputs' psf images, one per input.")
    kernel: list[str] = Field(default_factory=list, description="Kernel images, one per "
                              "input: written, or read when convolution is kernel. Empty, "
                              "ker + the input's name.")
    output: list[str] = Field(default_factory=list, description="Matched images, one per "
                              "input. Empty, only the kernels are computed.")
    convolution: Literal["image", "psf", "kernel"] = Field(
        "image", description="image: the kernel from objects in both images; psf: from psf "
                             "images of both; kernel: read from the kernel images.")
    dnx: int = Field(31, ge=1, description="Width in x of each object's data region (made "
                     "odd).")
    dny: int = Field(31, ge=1, description="Width in y of the data region.")
    pnx: int = Field(15, ge=1, description="Width in x of the kernel (made odd); the "
                     "background is fitted to the data region outside it.")
    pny: int = Field(15, ge=1, description="Width in y of the kernel.")
    center: bool = Field(True, description="Centre the objects (marginal centroid in a "
                         "box of the kernel's size) before cutting the data regions.")
    background: str = Field("median", description="Background subtracted from each data "
                            "region, fitted outside the kernel area: none, mean, median or "
                            "plane. Two numbers (input, reference) are accepted as IRAF "
                            "accepts them, and fit a median as IRAF does.")
    loreject: float | None = Field(None, description="Low-side k-sigma rejection of the "
                                   "background fit; empty, none.")
    hireject: float | None = Field(None, description="High-side k-sigma rejection.")
    apodize: float = Field(0.0, ge=0.0, le=0.5, description="Fraction of each end of the "
                           "data regions tapered by a cosine bell.")
    fluxratio: float | None = Field(None, description="Reference over input integrated "
                                    "flux. Empty: from the transforms' zero frequency.")
    filter: Literal["none", "cosbell", "replace", "model"] = Field(
        "replace", description="cosbell: a cosine bell over the frequencies; replace: where "
                               "the input's transform is below threshold, a Gaussian "
                               "fitted to the rest; model: the Gaussian everywhere.")
    sx1: float | None = Field(None, description="Inner x frequency of the cosine bell "
                              "(empty: 0).")
    sx2: float | None = Field(None, description="Outer x frequency of the cosine bell "
                              "(empty: the Nyquist frequency).")
    sy1: float | None = Field(None, description="Inner y frequency of the cosine bell.")
    sy2: float | None = Field(None, description="Outer y frequency of the cosine bell.")
    radsym: bool = Field(False, description="A radially symmetric cosine bell.")
    threshold: float = Field(0.2, ge=0.0, le=1.0, description="Fraction of the input "
                             "transform's peak below which replace models the kernel.")
    normfactor: float | None = Field(1.0, description="Sum the kernel is normalized to; "
                                     "empty, not normalized.")
    boundary: Literal["constant", "nearest", "reflect", "wrap"] = Field(
        "nearest", description="Boundary extension of the convolution.")
    constant: float = Field(0.0, description="Value for constant boundary extension.")
    interactive: bool = Field(False, description="IRAF's cursor mode; not in harwood.")
    verbose: bool = Field(True, description="Print what is computed.")

    @field_validator("background")
    @classmethod
    def _background(cls, v):
        from ..core.psfmatch import BACKGROUNDS, _dic, _two_numbers
        if _dic(v, BACKGROUNDS) or _two_numbers(v) is not None:
            return v
        raise ValueError("background is none, mean, median, plane, or two numbers")

    @field_validator("interactive")
    @classmethod
    def _no_cursor(cls, v):
        if v:
            raise ValueError("psfmatch's interactive mode needs IRAF's image and "
                             "graphics cursors; harwood runs the batch mode only")
        return v


@register
class Psfmatch(Task[PsfmatchParams]):
    """IRAF's psfmatch, batch mode: the matching kernel from objects, psfs or
    a kernel image, and the input convolved with it."""

    name = "psfmatch"
    package = "immatch"
    description = "Match the point spread functions of images by convolution."
    Params = PsfmatchParams

    def plan(self, params: PsfmatchParams) -> list[Step]:
        how = ("kernel images read" if params.convolution == "kernel"
               else f"kernel from {params.convolution}, {params.filter} filter")
        return [Step("psfmatch", f"{len(params.input)} image(s), {how}",
                     why=WHY["psfmatch"])]

    def execute(self, params: PsfmatchParams) -> TaskResult:  # noqa: C901
        import numpy as np
        from astropy.io import fits

        from ..core import images, provenance
        from ..core import psfmatch as P

        def names_of(items, specs):
            return (list(items) if len(items) == len(specs)
                    else [str(getattr(sp, "path", sp)) for sp in specs])

        def as2d(a):
            a = np.asarray(a, dtype=np.float32)
            return (a.reshape(1, -1) if a.ndim == 1 else a), a.ndim

        specs = images.expand(params.input)
        names = names_of(params.input, specs)
        mode = params.convolution
        kind, numbers = P.background_kind(params.background)
        warnings = []
        if numbers:
            warnings.append(advice.warn(
                "background: two numbers select IRAF's PM_NUMBER, which has the value of "
                "PM_BMEDIAN: a median is fitted, as in IRAF",
                "give mean, median or plane"))
        refspecs, psfspecs, objfiles = [], [], []
        if mode != "kernel":
            refspecs = images.expand(params.reference)
            if not refspecs:
                advice.fail("The reference image list is empty.",
                            "give a reference image, or convolution=kernel")
            if len(refspecs) > 1 and len(refspecs) != len(specs):
                advice.fail("The number of reference and input images is not the same.",
                            "give one reference for all the inputs, or one per input")
            if not params.psfdata.strip():
                advice.fail("The objects list is empty.",
                            "give a file of x y object positions, or the psf images")
            if mode == "image":
                if P._two_numbers(params.psfdata) is None:
                    objfiles = images.split_list(params.psfdata)
                    if objfiles and len(refspecs) != len(objfiles):
                        advice.fail("The number of reference images and objects lists is "
                                    "not the same", "give one objects file per reference")
            else:
                psfspecs = images.expand(params.psfdata)
                if len(psfspecs) != len(specs):
                    advice.fail("The number of input and psf images is not the same",
                                "give one psf image per input")
        if params.kernel and len(params.kernel) != len(specs):
            advice.fail("The number of input and kernel images is not the same.",
                        "give one kernel image per input")
        destinations: list = []
        if params.output:
            try:
                destinations = [str(d) for d in
                                images.outputs_for(specs, ",".join(params.output))]
            except ValueError:
                destinations = []
            if len(destinations) != len(specs):
                advice.fail("The number of input and output images are not the same.",
                            "give one output image per input")

        pm = P.PM(convolution=mode, dnx=params.dnx, dny=params.dny, pnx=params.pnx,
                  pny=params.pny, center=params.center, background=kind,
                  loreject=params.loreject, hireject=params.hireject,
                  apodize=params.apodize, fluxratio=params.fluxratio, filter=params.filter,
                  sx1=params.sx1, sx2=params.sx2, sy1=params.sy1, sy2=params.sy2,
                  radsym=params.radsym, threshold=params.threshold,
                  normfactor=params.normfactor)
        say: list[str] = []
        outputs, history = [], []
        ref = refpsf = None
        refdim = None
        for n, spec in enumerate(specs):
            src = names[n]
            newref = False
            inpsf = None
            if mode != "kernel":
                if n < len(refspecs):
                    rdata, _ = images.read(refspecs[n])
                    if np.ndim(rdata) > 2:
                        advice.fail("Reference psf/image must be 1D or 2D")
                    ref, refdim = as2d(rdata)
                    if mode == "image" and not P.regions_from_text(pm, ref, refdim,
                                                                   params.psfdata):
                        lines = None
                        if n < len(objfiles):
                            try:
                                lines = Path(objfiles[n]).read_text(
                                    encoding="utf-8", errors="replace").splitlines()
                            except OSError:
                                lines = []
                        if lines is not None:
                            P.regions_from_file(pm, ref, refdim, lines)
                    if mode == "image" and not pm.regions:
                        advice.fail("The objects list is empty.",
                                    "give positions of objects at least dnx/2 and dny/2 "
                                    "inside the reference image")
                    newref = True
                if mode == "psf":
                    pdata, _ = images.read(psfspecs[n])
                    if np.ndim(pdata) != refdim:
                        advice.fail("Image and reference psf must have same "
                                    "dimensionality")
                    inpsf, _ = as2d(pdata)
                    if inpsf.shape != ref.shape:
                        advice.fail("Image and reference psf are not the same size")
                    refpsf = ref
                    newref = True
            data, header = images.read(spec)
            if np.ndim(data) > 2:
                advice.fail("Input image must be 1D or 2D")
            if refdim is not None and np.ndim(data) != refdim:
                advice.fail("Input and reference images must have same dimensionality")
            img, ndim = as2d(data)
            kname = params.kernel[n] if params.kernel else P.kernel_name(src)
            kpath = Path(kname if Path(kname).suffix else f"{kname}.fits")
            kdata = None
            if mode == "kernel":
                if not kpath.exists():
                    advice.fail(f"Cannot open image ({kname})",
                                "convolution=kernel reads the kernel images")
                kdata, _ = images.read(str(kpath))
            ok = P.psfm(pm, ref, img, ndim, newref, refpsf=refpsf, inpsf=inpsf,
                        kernel=kdata)
            if ok:
                if params.verbose:
                    say.append(f"Completed computing/reading kernel {kname} for image {src}")
                if mode != "kernel":
                    # IRAF writes the kernel's pixels only when verbose (sic: with
                    # verbose=no it leaves an empty image); harwood always does.
                    khdr = fits.Header()
                    line = (f"psfmatch: kernel {kname} for {src}, flux ratio "
                            f"{float(pm.ratio):g}, {params.filter} filter")
                    provenance.stamp_header(khdr, [line])
                    kpath.parent.mkdir(parents=True, exist_ok=True)
                    fits.PrimaryHDU(pm.conv, khdr).writeto(kpath, overwrite=True)
                    outputs.append(kpath)
                    history.append(line)
            elif params.verbose:
                say.append(f"Error computing/reading kernel {kname} for image {src}")
            if destinations:
                dst = destinations[n]
                if params.verbose:
                    say.append(f"\tComputing matched image {dst} ...")
                if pm.conv is not None:
                    out = P.pconvolve(data, pm.conv, params.boundary, params.constant)
                    pixtype = images.iraf_type(header)
                    header = header.copy()
                    line = f"psfmatch: {src} -> {dst}, convolved with {kname}"
                    provenance.stamp_header(header, [line])
                    for key in ("BSCALE", "BZERO"):
                        header.remove(key, ignore_missing=True)
                    path = Path(dst if Path(dst).suffix else f"{dst}.fits")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    fits.PrimaryHDU(images.as_type(out, pixtype), header).writeto(
                        path, overwrite=True)
                    outputs.append(path)
                    history.append(line)
        return TaskResult(outputs=outputs, history=history, steps=self.plan(params),
                          warnings=warnings, stdout=say or None)


# ------------------------------------------------------------------- linmatch


class LinmatchParams(TaskParams):
    input: list[str] = Field(..., description="Input images, to be matched to the "
                             "reference.")
    reference: list[str] = Field(..., description="Reference images, or reference "
                                 "photometry files (scaling photometry): one for all, or "
                                 "one per input. Not read when scaling is file or numbers.")
    regions: str = Field(..., description="Reference image regions: sections, 'grid nx "
                         "ny', 'x y,' centres each followed by a comma, or a file of "
                         "sections or of x y centres, one per reference; the input "
                         "photometry files with scaling photometry.")
    lintransform: Path = Field(..., description="The scaling database: written (appended "
                               "to), or read when scaling is file.")
    output: list[str] = Field(default_factory=list, description="Scaled images, one per "
                              "input. Empty, the scale factors are only measured.")
    databasefmt: bool = Field(True, description="Write an IRAF database (one record per "
                              "image); otherwise one line 'image bscale bzero bserr bzerr' "
                              "per image.")
    append: bool = Field(True, description="Append to an existing database.")
    records: list[str] = Field(default_factory=list, description="Record names, one per "
                               "input. Empty, the input image names.")
    shifts: list[Path] = Field(default_factory=list, description="Shift files, one per "
                               "reference image: a line 'xshift yshift' per input, from "
                               "the input to the reference.")
    xshift: float = Field(0.0, description="x shift from the input to the reference, "
                          "without a shifts file.")
    yshift: float = Field(0.0, description="y shift from the input to the reference.")
    dnx: int = Field(31, ge=1, description="Width in x of the region around each x y "
                     "centre.")
    dny: int = Field(31, ge=1, description="Width in y of the region.")
    maxnregions: int = Field(100, ge=1, description="Most regions or objects used.")
    scaling: str = Field("mean mean", description="bscale and bzero algorithms: mean, "
                         "median, mode, fit (a line through the pixels), photometry, "
                         "file, or numbers. bzero's is used only when bscale is a "
                         "number, as in IRAF.")
    datamin: float | None = Field(None, description="Minimum good data value.")
    datamax: float | None = Field(None, description="Maximum good data value.")
    maxiter: int = Field(10, ge=1, description="Iterations of the least squares fits.")
    nreject: int = Field(0, ge=0, description="Rejection cycles.")
    loreject: float | None = Field(None, description="Low-side rejection, in sigma.")
    hireject: float | None = Field(None, description="High-side rejection, in sigma.")
    gain: str = Field("1.0 1.0", description="Gain (e-/adu) of the reference and input, "
                      "or a header keyword.")
    readnoise: str = Field("0.0 0.0", description="Readout noise (e-) of the reference "
                           "and input, or a header keyword.")
    interactive: bool = Field(False, description="IRAF's cursor mode; not in harwood.")
    verbose: bool = Field(True, description="Print the scale factors of each image.")

    @field_validator("interactive")
    @classmethod
    def _no_cursor(cls, v):
        if v:
            raise ValueError("linmatch's interactive mode needs IRAF's image and "
                             "graphics cursors; harwood runs the batch mode only")
        return v


@register
class Linmatch(Task[LinmatchParams]):
    """IRAF's linmatch, batch mode: bscale and bzero from regions, fits,
    photometry, numbers or the database, and the images scaled."""

    name = "linmatch"
    package = "immatch"
    description = "Match the intensity scales of images with a linear transformation."
    Params = LinmatchParams

    def plan(self, params: LinmatchParams) -> list[Step]:
        return [Step("linmatch", f"{len(params.input)} image(s), scaling {params.scaling}",
                     why=WHY["linmatch"])]

    def execute(self, params: LinmatchParams) -> TaskResult:  # noqa: C901
        import numpy as np
        from astropy.io import fits

        from ..core import images, provenance
        from ..core import linmatch as L
        from ..core import xregister as X

        specs = images.expand(params.input)
        names = (list(params.input) if len(params.input) == len(specs)
                 else [str(getattr(sp, "path", sp)) for sp in specs])
        bs, bz, cbs, cbz = L.parse_scaling(params.scaling)
        rg, ig, gkey = L.parse_noise(params.gain, 1.0)
        rr, ir, rkey = L.parse_noise(params.readnoise, 0.0)
        ls = L.LS(bsalg=bs, bzalg=bz, cbscale=cbs, cbzero=cbz, dnx=params.dnx,
                  dny=params.dny, maxnregions=params.maxnregions, maxiter=params.maxiter,
                  datamin=params.datamin, datamax=params.datamax, nreject=params.nreject,
                  loreject=params.loreject, hireject=params.hireject, rgain=rg, igain=ig,
                  rreadnoise=rr, ireadnoise=ir)
        nodata = "file" in (bs, bz) or (bs == L.NUMBER and bz == L.NUMBER)
        phot = not nodata and "photometry" in (bs, bz)
        refs: list = []
        refnames: list = []
        regfiles: list = []
        shiftfiles = [str(p) for p in params.shifts]
        if phot:
            refs = images.split_list(",".join(params.reference))
            if not refs:
                advice.fail("The reference photometry list is empty.",
                            "give the reference photometry files")
            if len(refs) > 1 and len(refs) != len(specs):
                advice.fail("The number of reference photometry files and input images "
                            "is not the same.", "give one file for all, or one per input")
            regfiles = images.split_list(params.regions)
            if len(regfiles) != len(specs):
                advice.fail("The number of input photometry files and images are not "
                            "the same.", "give one photometry file per input in regions")
            refnames = refs
        elif not nodata:
            refs = images.expand(params.reference)
            refnames = (list(params.reference) if len(params.reference) == len(refs)
                        else [str(getattr(sp, "path", sp)) for sp in refs])
            if not refs:
                advice.fail("The reference image list is empty.",
                            "give a reference image, or scaling file or numbers")
            if len(refs) > 1 and len(refs) != len(specs):
                advice.fail("The number of reference and input images is not the same.",
                            "give one reference for all the inputs, or one per input")
            regfiles = [] if not params.regions.strip() else \
                [str(p) for p in images.split_list(params.regions)]
            if shiftfiles and len(refs) != len(shiftfiles):
                advice.fail("The number of shifts files and images is not the same.",
                            "give one shifts file per reference image")
        destinations: list = []
        if params.output:
            try:
                destinations = [str(d) for d in
                                images.outputs_for(specs, ",".join(params.output))]
            except ValueError:
                destinations = []
            if len(destinations) != len(specs):
                advice.fail("The number of input and output images are not the same.",
                            "give one output image per input")
        if params.records and len(params.records) != len(specs):
            advice.fail("Input image and record lists are not the same length",
                        "give one record name per input image")
        db = Path(params.lintransform)
        dformat = params.databasefmt
        readmode = bs == "file" and bz == "file"
        readback: list[str] = []
        if readmode:
            if not db.exists():
                advice.fail(f"Cannot open file ({db})",
                            "scaling file reads the scale factors from an existing file")
            if not dformat:
                readback = db.read_text(encoding="utf-8", errors="replace").splitlines()
        elif not params.append and db.exists():
            advice.fail("The shifts database file already exists",
                        "remove it, name another, or set append")

        def as2d(a):
            a = np.asarray(a, dtype=np.float32)
            return (a.reshape(1, -1) if a.ndim == 1 else a), a.ndim

        def noise(header, key, path):
            if key is None:
                return None
            try:
                v = float(header[key])
            except (KeyError, TypeError, ValueError):
                warnings.append(advice.warn(
                    f"Warning: Image {path}  Keyword {key} not found.",
                    "give the value itself, or the right keyword"))
                return None
            return v if v > 0 else None

        say: list[str] = []
        text: list[str] = []
        outputs, history, warnings = [], [], []
        ref = None
        rdim = None
        refimage = "reference"
        shiftlines: list[str] | None = None
        photfile = ""
        for n, spec in enumerate(specs):
            src = names[n]
            if phot:
                if n < len(refs):
                    lines = Path(refs[n]).read_text(encoding="utf-8",
                                                    errors="replace").splitlines()
                    refimage = X.cluster_name(refs[n])
                    if L.read_phot(ls, lines, ref=True) <= 0:
                        advice.fail("The reference photometry file is empty.")
            elif not nodata and n < len(refs):
                rdata, rhdr = images.read(refs[n])
                if np.ndim(rdata) > 2:
                    advice.fail("Referenc image must be 1D or 2D")
                ref, rdim = as2d(rdata)
                rpath = str(getattr(refs[n], "path", refs[n]))
                g = noise(rhdr, gkey, Path(rpath).name)
                if g is not None:
                    ls.rgain = np.float32(g)
                r = noise(rhdr, rkey, Path(rpath).name)
                if r is not None:
                    ls.rreadnoise = np.float32(r)
                refimage = X.cluster_name(refnames[n])
                if L.regions_for(ls, params.regions, regfiles, ref.shape[1],
                                 ref.shape[0], rdim) <= 0:
                    advice.fail("The regions list is empty.",
                                "give sections, 'grid nx ny', 'x y,' centres or a "
                                "regions file")
                if shiftfiles:
                    sf = shiftfiles.pop(0)
                    try:
                        shiftlines = Path(sf).read_text(encoding="utf-8",
                                                        errors="replace").splitlines()
                    except OSError:
                        advice.fail(f"Cannot open file ({sf})")
            img = header = data = None
            if destinations or ref is not None:
                data, header = images.read(spec)
                if np.ndim(data) > 2:
                    advice.fail("Input images must be 1D or 2D")
                if ref is not None and np.ndim(data) != rdim:
                    advice.fail("Input images must have same dimensionality as reference "
                                "images.")
                img, idim = as2d(data)
                ipath = Path(str(getattr(spec, "path", src))).name
                g = noise(header, gkey, ipath)
                if g is not None:
                    ls.igain = np.float32(g)
                r = noise(header, rkey, ipath)
                if r is not None:
                    ls.ireadnoise = np.float32(r)
            image = X.cluster_name(src)
            if phot:
                photfile = regfiles[n]
                lines = Path(photfile).read_text(encoding="utf-8",
                                                 errors="replace").splitlines()
                # IRAF's check for fewer objects than the reference compares
                # the count with itself (rg_lrphot has set it): never fires.
                if L.read_phot(ls, lines, ref=False) <= 0:
                    advice.fail("The input photometry file is empty.")
            record = params.records[n] if params.records else src
            if shiftlines is not None:
                xs = ys = np.float32(0)
                while shiftlines:
                    xy = L._two_reals(shiftlines.pop(0))
                    if xy is not None:
                        xs, ys = xy
                        break
                ls.sxshift, ls.syshift = xs, ys
            else:
                ls.sxshift = np.float32(params.xshift)
                ls.syshift = np.float32(params.yshift)
            ls.stderr = []
            if readmode:
                vals = (np.float32(1), np.float32(0), L.INDEFR, L.INDEFR)
                if dformat:
                    from ..core.geotran import GeotranError, dtgetr, read_record
                    try:
                        rec = read_record(db, record)
                        vals = tuple(dtgetr(rec, k)
                                     for k in ("bscale", "bzero", "bserr", "bzerr"))
                    except GeotranError:
                        pass
                elif n < len(readback):
                    w = readback[n].split()
                    nums = [L._ctor(x) for x in w[1:5]]
                    if len(w) >= 5 and w[0] == image and all(v is not None for v in nums):
                        vals = tuple(nums)
                ls.tbscale, ls.tbzero, ls.tbserr, ls.tbzerr = \
                    (np.float32(v) for v in vals)
            else:
                L.scale(ls, ref, img, rdim, None if img is None else idim, refimage, image)
                if dformat:
                    text.append(L.db_record(ls, record, image, refimage))
                else:
                    text.append(L.text_record(image, ls.tbscale, ls.tbzero, ls.tbserr,
                                              ls.tbzerr))
            for line in ls.stderr:
                warnings.append(advice.warn(line, "move the region inside both images, "
                                            "or check datamin and datamax"))
            if params.verbose:
                who = photfile if phot else src
                say.append(f"Average scale factors from {who} to {refimage} are "
                           f"{L._g(ls.tbscale)} {L._g(ls.tbzero)}")
            if destinations:
                dst = destinations[n]
                if params.verbose:
                    say.append(f"\tScaling image {src} to image {dst} ...")
                out = L.apply(data, ls.tbscale, ls.tbzero)
                pixtype = images.iraf_type(header)
                header = header.copy()
                line = (f"linmatch: {src} -> {dst}, bscale {L._g(ls.tbscale)} bzero "
                        f"{L._g(ls.tbzero)}")
                provenance.stamp_header(header, [line])
                for key in ("BSCALE", "BZERO"):
                    header.remove(key, ignore_missing=True)
                path = Path(dst if Path(dst).suffix else f"{dst}.fits")
                path.parent.mkdir(parents=True, exist_ok=True)
                fits.PrimaryHDU(images.as_type(out, pixtype), header).writeto(
                    path, overwrite=True)
                outputs.append(path)
                history.append(line)
        if not readmode and text:
            mode = "a" if (params.append and dformat) else "w"
            with open(db, mode, encoding="utf-8") as fd:
                fd.write("".join(text))
            outputs.insert(0, db)
        return TaskResult(outputs=outputs, history=history, steps=self.plan(params),
                          warnings=warnings, stdout=say or None)
