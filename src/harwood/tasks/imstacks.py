"""images.imutil: images of another pixel type, functions and ratios of them, and images
taken apart and put together.

``chpixtype``   the same pixels stored in another type
``imfunction``  a function of every pixel
``imdivide``    a ratio, brought to a level
``imslice``     an image cut into images of one axis less
``imstack``     images piled up into one of one axis more
``imtile``      images side by side on a grid
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult, format_field, uncertainty_field
from .imgeom import PIXTYPE, _type
from .irred import INPUT, _lists, _place, _save, _target

FUNCTION = Literal["log10", "alog10", "ln", "aln", "sqrt", "square", "cbrt", "cube", "abs",
                   "neg", "cos", "sin", "tan", "acos", "asin", "atan", "hcos", "hsin", "htan",
                   "reciprocal"]

WHY = {
    "type": "The pixels are the same, stored in another type. A real one holds fractions and "
            "negative numbers; an integer one takes no fractions, which are cut and not "
            "rounded, and stops at 32767 (short), 65535 (ushort) or about 2e9 (int, long).",
    "only": "Images of another type are left as they are, and not copied.",
    "function": "The function of each pixel. The output is real, or double when the input is; "
                "abs and neg keep the input's type.",
    "domain": "A pixel the function has no value for -- the logarithm of a negative, one over "
              "zero -- gets the number IRAF gives it, and is flagged as no data.",
    "divide": "Pixel by pixel. Where the denominator is zero the output is --constant, and "
              "the pixel is flagged as no data.",
    "numerator": "The ratio is multiplied by one number, so that its mean is the numerator's: "
                 "an image divided by a flat keeps its level of counts.",
    "mean": "The ratio is multiplied by one number, so that its mean is --mean.",
    "norescale": "The ratio is left as it comes out.",
    "slice": "One image for each pixel of the axis that is cut, numbered from 001. The others "
             "keep their pixels, their order and their coordinates.",
    "slice wcs": "The axis that was cut stays in the header's world coordinates: a plane of a "
                 "cube still knows its wavelength. WAXMAP says which axes the image has.",
    "stack": "The images are piled up along a new last axis, in the order they were given: a "
             "list of frames becomes a cube. They must have the same size.",
    "stack wcs": "The header is the first image's. The new axis counts the images, from 1; "
                 "for planes cut from a cube it is the axis they had lost, and right only if "
                 "they are in a row.",
    "tile": "The images go side by side in the order they were given. No pixel is resampled, "
            "and the output has no world coordinates: neighbours in it are not neighbours in "
            "the sky.",
    "median": "The median of each image says its level; taking it off puts images with "
              "different skies on one level.",
}


class _Kept(TaskParams):
    uncertainty: Literal["VAR", "ERR", "UNCERT"] = uncertainty_field()
    format: Literal["harwood", "iraf"] = format_field()


def _fitted(data, pixtype: str, name: str):
    """Pixels that fit an integer type, and a warning when some did not: IRAF lets them wrap
    round, and 40000 becomes -25536."""
    import numpy as np

    from ..core import images

    kind = np.dtype(images.PIXTYPES[pixtype])
    if kind.kind == "f":
        return data, []
    limits, whole = np.iinfo(kind), np.trunc(np.asarray(data, np.float64))
    lost = ~((whole >= limits.min) & (whole <= limits.max))
    if not lost.any():
        return data, []
    held = np.clip(np.nan_to_num(whole, nan=0.0), limits.min, limits.max)
    return held, [advice.warn(
        f"{name}: {int(lost.sum())} pixels do not fit in {pixtype}, which goes from "
        f"{limits.min} to {limits.max}: they were set to the nearest it holds.",
        "real holds them all.")]


def _new(notes, warnings) -> None:
    warnings += [n for n in notes if n not in warnings]


# --------------------------------------------------------------- chpixtype

class ChpixtypeParams(_Kept):
    input: str = Field(..., description=INPUT, json_schema_extra={"positional": True})
    output: str = Field(..., description="One image for each input; the input's own name "
                                         "writes over it.",
                        json_schema_extra={"positional": True})
    newpixtype: Literal["ushort", "short", "int", "long", "real", "double"] = Field(
        ..., description="The type to store them in. long is int in a FITS file.",
        json_schema_extra={"positional": True})
    oldpixtype: Literal["all", "ushort", "short", "int", "long", "real", "double"] = Field(
        "all", description="Convert only the images that have this type.")
    verbose: bool = Field(True, description="Say what became of each image.")


@register
class Chpixtype(Task[ChpixtypeParams]):
    """IRAF's chpixtype, from images/imutil/src/t_chpix.x. Checked pixel for pixel against
    IRAF 2.18; what does not fit an integer type stops at its limit."""

    name = "chpixtype"
    package = "imutil"
    description = "Store images in another pixel type."
    Params = ChpixtypeParams

    def plan(self, params: ChpixtypeParams) -> list[Step]:
        steps = [Step("convert", f"{params.input} to {params.newpixtype}", why=WHY["type"]),
                 Step("write", params.output)]
        if params.oldpixtype != "all":
            steps.insert(0, Step("choose", f"only the {params.oldpixtype} ones",
                                 why=WHY["only"]))
        return steps

    def execute(self, params: ChpixtypeParams) -> TaskResult:
        from ..core import mef

        specs, given, names = _lists(params.input, params.output)
        said, outputs, warnings = [], [], []
        for spec, label, name in zip(specs, given, names, strict=True):
            kind = _type(spec)
            what = f"Image: {label} ({kind}) -> Image: {name} ({params.newpixtype})"
            if params.oldpixtype not in ("all", kind):
                said.append(f"Cannot change {what}")
                continue
            data, header, var, quality = mef.load(spec)
            data, notes = _fitted(data, params.newpixtype, label)
            warnings += notes
            written, notes = _save(
                _target(name), data, header, var, quality, params,
                f"chpixtype: {spec}, {kind} to {params.newpixtype}", params.newpixtype)
            said.append(what)
            outputs += written
            _new(notes, warnings)
        if not outputs:
            warnings.append(advice.note(
                f"none of the images is {params.oldpixtype}: nothing was written",
                "leave --oldpixtype out to convert them all"))
        return TaskResult(outputs=outputs, steps=self.plan(params), warnings=warnings,
                          data={"text": said} if params.verbose else {"images": len(outputs)})


# -------------------------------------------------------------- imfunction

class ImfunctionParams(_Kept):
    input: str = Field(..., description=INPUT, json_schema_extra={"positional": True})
    output: str = Field(..., description="One image for each input; the input's own name "
                                         "writes over it.",
                        json_schema_extra={"positional": True})
    function: FUNCTION = Field(
        ..., description="The function. alog10 and aln are 10 and e to the power of the "
                         "pixel, the inverses of log10 and ln; hcos, hsin and htan are the "
                         "hyperbolic ones. Angles are in radians.",
        json_schema_extra={"positional": True})
    verbose: bool = Field(True, description="Say what was made of each image.")


@register
class Imfunction(Task[ImfunctionParams]):
    """IRAF's imfunction, from images/imutil/src/imfunction.x and imfuncs.gx. Checked pixel
    for pixel against IRAF 2.18, whose reciprocal of a double image is all zeros."""

    name = "imfunction"
    package = "imutil"
    description = "Apply a function to every pixel: logarithm, square root, absolute value."
    Params = ImfunctionParams

    def plan(self, params: ImfunctionParams) -> list[Step]:
        return [Step("compute", f"{params.function} of {params.input}", why=WHY["function"]),
                Step("check", "pixels the function has no value for", why=WHY["domain"]),
                Step("write", params.output)]

    def execute(self, params: ImfunctionParams) -> TaskResult:
        import numpy as np

        from ..core import dq, images, imfunction, mef

        specs, given, names = _lists(params.input, params.output)
        said, outputs, warnings, outside = [], [], [], 0
        for spec, label, name in zip(specs, given, names, strict=True):
            data, header, var, quality = mef.load(spec)
            kind = _type(spec)
            pixtype = kind if kind in ("real", "double") else "real"
            if params.function in imfunction.KEEPS and pixtype != kind:
                good = np.ones(data.shape, bool)
                out = np.abs(data) if params.function == "abs" else 0.0 - data
                pixtype = "int" if (params.function, kind) == ("neg", "ushort") else kind
                out, notes = _fitted(out, pixtype, label)
                warnings += notes
            else:
                out, good = imfunction.apply(params.function, images.as_type(data, pixtype),
                                             pixtype == "double")
            bad = int((~good).sum())
            outside += bad
            if bad:
                quality = quality | np.where(good, 0, dq.NO_DATA).astype(dq.DTYPE)
                value = np.unique(out[~good])
                warnings.append(advice.warn(
                    f"{label}: {params.function} has no value for {bad} pixels, or one too "
                    f"large: they were set to {' or '.join(f'{v:g}' for v in value[:2])}.",
                    "keep them out of what comes next: imreplace gives them another value, "
                    "and imstatistics leaves them out with --lower and --upper."))
            if var is not None:
                var = imfunction.variance(params.function, data, out, var, good)
            written, notes = _save(_target(name), out, header, var, quality, params,
                                   f"imfunction: {params.function} of {spec}", pixtype)
            said.append(f"{label} -> {name}  function: {params.function}")
            outputs += written
            _new(notes, warnings)
        steps = self.plan(params)
        steps[1].measured = {"without a value": outside}
        return TaskResult(outputs=outputs, steps=steps, warnings=warnings,
                          data={"text": said} if params.verbose else {"images": len(outputs)})


# ---------------------------------------------------------------- imdivide

class ImdivideParams(_Kept):
    numerator: str = Field(..., description="The image to divide.",
                           json_schema_extra={"positional": True})
    denominator: str = Field(..., description="The image to divide by.",
                             json_schema_extra={"positional": True})
    resultant: str = Field(..., description="The ratio. Its header is the numerator's.",
                           json_schema_extra={"positional": True})
    title: str = Field("*", description="The ratio's title. '*': the numerator's.")
    constant: float = Field(0.0, description="The value where the denominator is zero.")
    rescale: Literal["norescale", "mean", "numerator"] = Field(
        "numerator", description="Bring the ratio to the numerator's mean, to --mean, or "
                                 "leave it as it is.")
    mean: float = Field(1.0, description="The mean to give the ratio, with --rescale mean.")
    verbose: bool = Field(False, description="Print the means and the scale.")


@register
class Imdivide(Task[ImdivideParams]):
    """IRAF's imdivide, from images/imutil/src/t_imdivide.x: means and pixels in real.
    Checked pixel for pixel against IRAF 2.18."""

    name = "imdivide"
    package = "imutil"
    description = "Divide one image by another and bring the ratio to a level."
    Params = ImdivideParams

    def plan(self, params: ImdivideParams) -> list[Step]:
        how = {"norescale": "none", "mean": f"to a mean of {params.mean:g}",
               "numerator": "to the numerator's mean"}[params.rescale]
        return [Step("divide", f"{params.numerator} / {params.denominator}",
                     why=WHY["divide"]),
                Step("rescale", how, why=WHY[params.rescale],
                     skipped=params.rescale == "norescale",
                     reason="--rescale norescale" if params.rescale == "norescale" else ""),
                Step("write", params.resultant)]

    def execute(self, params: ImdivideParams) -> TaskResult:
        import numpy as np

        from ..core import imfunction, iraffmt, mef
        from .imutil import _arith

        a, header, va, qa = mef.load(params.numerator)
        b, _, vb, qb = mef.load(params.denominator)
        if a.ndim != b.ndim:
            advice.fail(f"The images have different dimensions: {params.numerator} has "
                        f"{a.ndim} axes and {params.denominator} has {b.ndim}",
                        "a section takes one plane of a cube, as in 'cube.fits[*,*,1]'")
        if a.shape != b.shape:
            size = [" x ".join(map(str, d.shape[::-1])) for d in (a, b)]
            advice.fail(f"The images have different sizes: {params.numerator} is {size[0]} "
                        f"and {params.denominator} {size[1]}",
                        "cut them to the same size with a section, as in "
                        "'image.fits[1:100,*]'")
        out = imfunction.divide(a, b, params.constant)
        _, var, quality = _arith(a, b, va, vb, qa, qb, "/", params.constant)
        warnings, zeros = [], int((b == 0).sum())
        if zeros:
            warnings.append(advice.warn(
                f"{params.denominator} is zero in {zeros} pixels: the ratio has "
                f"{params.constant:g} there, and its mean counts them.",
                "with many of them, choose with --constant a value near the ratio's own."))
        means = [imfunction.mean(d) for d in (a, b, out)]
        names = (params.numerator, params.denominator, params.resultant)
        said = ["Task imdivide:"]
        said += [f"    {n}: Mean = {iraffmt.g(float(m))}"
                 for n, m in zip(names, means, strict=True)]
        steps = self.plan(params)
        steps[0].measured = {"mean": float(means[2])}
        if params.rescale != "norescale":
            if means[2] == 0:
                advice.fail("the mean of the ratio is zero: no scale brings it to another",
                            "use --rescale norescale")
            level = np.float32(params.mean) if params.rescale == "mean" else means[0]
            scale = np.float32(level / means[2])
            out = out * scale
            var = None if var is None else var * float(scale) ** 2
            said.append(f"    {params.resultant}: Scale = {iraffmt.g(float(scale))}")
            steps[1].measured = {"scale": float(scale)}
        if params.title != "*":
            header["OBJECT"] = params.title
        written, notes = _save(
            _target(params.resultant, "resultant"), out, header, var, quality, params,
            f"imdivide: {params.numerator} / {params.denominator}, rescale "
            f"{params.rescale}")
        return TaskResult(outputs=written, steps=steps, warnings=[*warnings, *notes],
                          data={"text": said} if params.verbose
                          else {"mean": float(imfunction.mean(out))})


# ----------------------------------------------------------------- imslice

def _numbered(name: str, number: int) -> str:
    """IRAF's %s%03d, before the .fits when the name has one."""
    from ..core import images

    suffix = images.fits_suffix(name)
    return f"{name[:len(name) - len(suffix)] if suffix else name}{number:03d}{suffix}"


class ImsliceParams(_Kept):
    input: str = Field(..., description=INPUT, json_schema_extra={"positional": True})
    output: str = Field(..., description="A name for each input; the slices are the name "
                                         "with 001, 002, ... after it.",
                        json_schema_extra={"positional": True})
    slice_dimension: int = Field(
        ..., ge=1, le=7, description="The axis to cut: 3 gives the planes of a cube, 2 the "
                                     "lines of an image, 1 its columns.",
        json_schema_extra={"positional": True})
    verbose: bool = Field(True, description="Say where each slice went.")


@register
class Imslice(Task[ImsliceParams]):
    """IRAF's imslice, from images/imutil/src/t_imslice.x: pixels and world system as IRAF
    2.18's."""

    name = "imslice"
    package = "imutil"
    description = "Cut an image into images with one axis less: a cube into its planes."
    Params = ImsliceParams

    def plan(self, params: ImsliceParams) -> list[Step]:
        return [Step("slice", f"{params.input} along axis {params.slice_dimension}",
                     why=WHY["slice"]),
                Step("write", ", ".join(f"{name.strip()}001..." for name in
                                        params.output.split(",")), why=WHY["slice wcs"])]

    def execute(self, params: ImsliceParams) -> TaskResult:
        import copy

        import numpy as np

        from ..core import imdims, imwcs

        specs, given, names = _lists(params.input, params.output)
        axis = params.slice_dimension
        said, outputs, warnings = [], [], []
        for spec, label, name in zip(specs, given, names, strict=True):
            data, header, var, quality, mw = imdims.load(spec)
            if data.ndim == 1 or axis > data.ndim:
                warnings.append(advice.warn(
                    f"Image {label} is 1 dimensional." if data.ndim == 1 else
                    f"Image {label} has fewer than {axis} dimensions.",
                    "it was left out: there is nothing to cut in it" if data.ndim == 1 else
                    f"it was left out: cut it along one of its {data.ndim} axes"))
                continue
            kind, size = _type(spec), list(data.shape[::-1])
            for element in range(1, size[axis - 1] + 1):
                def plane(array, at=data.ndim - axis, k=element - 1):
                    return None if array is None else np.take(array, k, axis=at)

                one, world = header.copy(), copy.deepcopy(mw)
                imdims.cut(world, axis, element)
                imwcs.saveim(world, one)
                del one["NAXIS"]
                out = plane(data)
                target = _numbered(name, element)
                written, notes = _save(_target(target), out, one, plane(var), plane(quality),
                                       params, f"imslice: {spec}, {element} along axis "
                                               f"{axis}", kind)
                outputs += written
                _new(notes, warnings)
                source = [f"1:{n}" for n in size]
                source[axis - 1] = str(element)
                left = ",".join(f"1:{n}" for n in out.shape[::-1])
                said.append(f"Copied image {label} [{','.join(source)}] -> {target} [{left}]")
        return TaskResult(outputs=outputs, steps=self.plan(params), warnings=warnings,
                          data={"text": said} if params.verbose else {"images": len(outputs)})


# ----------------------------------------------------------------- imstack

class ImstackParams(_Kept):
    images: list[str] = Field(..., description="The images to pile up, in order. Lists, "
                                               "globs and sections expand.",
                              json_schema_extra={"positional": True})
    output: str = Field(..., description="The stack.", json_schema_extra={"positional": True})
    title: str = Field("*", description="Its title. '*': the first image's.")
    pixtype: PIXTYPE = Field("", description="Its pixel type. Empty: the first image's.")


@register
class Imstack(Task[ImstackParams]):
    """IRAF's imstack, from images/imutil/src/t_imstack.x: pixels and world system as IRAF
    2.18's."""

    name = "imstack"
    package = "imutil"
    description = "Pile images up into one with an axis more: frames into a cube."
    Params = ImstackParams

    def plan(self, params: ImstackParams) -> list[Step]:
        return [Step("stack", ", ".join(params.images), why=WHY["stack"]),
                Step("write", params.output, why=WHY["stack wcs"])]

    def execute(self, params: ImstackParams) -> TaskResult:
        import numpy as np

        from ..core import images, imdims, imwcs

        specs = images.expand(params.images)
        if not specs:
            advice.fail(f"{', '.join(params.images)} matches no image", "check the name",
                        FileNotFoundError)
        kinds = [_type(spec) for spec in specs]
        kind = params.pixtype or kinds[0]
        parts, header, mw, warnings = [], None, None, []
        for spec in specs:
            data, head, var, quality, world = imdims.load(spec)
            if header is None:
                header, mw = head, world
            elif data.shape != parts[0][0].shape:
                size = [" x ".join(map(str, d.shape[::-1])) for d in (parts[0][0], data)]
                advice.fail(f"Input images not consistent: {specs[0]} is {size[0]} and "
                            f"{spec} {size[1]}",
                            "cut them to the same size with a section, as in "
                            "'image.fits[1:100,1:100]'")
            data, notes = _fitted(data, kind, str(spec))
            warnings += notes
            parts.append((data, var, quality))
        whole = {"short", "ushort", "int", "long"}
        if kind in whole and any(k not in whole for k in kinds):
            warnings.append(advice.warn(
                f"some images are real and the stack is {kind}: their fractions were cut.",
                "--pixtype real keeps them."))
        out = np.stack([d for d, _, _ in parts])
        known = all(v is not None for _, v, _ in parts)
        var = np.stack([v for _, v, _ in parts]) if known else None
        quality = np.stack([q for _, _, q in parts])
        imwcs.saveim(imdims.grown(mw, out.ndim), header)
        del header["NAXIS"]
        if params.title not in ("*", "default"):
            header["OBJECT"] = params.title
        written, notes = _save(_target(params.output), out, header, var, quality, params,
                               f"imstack: {len(parts)} images, from {specs[0]}", kind)
        steps = self.plan(params)
        steps[0].measured = {"images": len(parts),
                             "size": " x ".join(map(str, out.shape[::-1]))}
        return TaskResult(outputs=written, steps=steps, warnings=[*warnings, *notes],
                          data={"images": len(parts),
                                "size": " x ".join(map(str, out.shape[::-1]))})


# ------------------------------------------------------------------ imtile

class ImtileParams(_Kept):
    input: str = Field(..., description="The images, in the order they are to be placed. "
                                        "Lists, globs and sections expand.",
                       json_schema_extra={"positional": True})
    output: str = Field(..., description="The tiled image.",
                        json_schema_extra={"positional": True})
    nctile: int = Field(..., ge=1, description="How many images side by side.",
                        json_schema_extra={"positional": True})
    nltile: int = Field(..., ge=1, description="How many rows of them.",
                        json_schema_extra={"positional": True})
    trim_section: str = Field("[*,*]", description="The part of each image that is placed; "
                                                   "'[*,-*]' turns it upside down.")
    missing_input: str = Field("", description="Places on the grid with no image, by their "
                                               "turn: '3,7-9'.")
    start_tile: Literal["ll", "lr", "ul", "ur"] = Field(
        "ll", description="Where the first image goes: lower or upper, left or right.")
    row_order: bool = Field(True, description="The images follow one another along the rows; "
                                              "off, up the columns.")
    raster_order: bool = Field(False, description="Each row (or column) starts at the side "
                                                  "where the last one ended, instead of "
                                                  "going back.")
    median_section: str = Field("", description="Measure the median of each image here; '[]' "
                                                "is all of it. Empty: no median.")
    subtract: bool = Field(False, description="Take its median off each image.")
    ncols: int | None = Field(None, description="Columns of the output, if more than the "
                                                "grid needs.")
    nlines: int | None = Field(None, description="Lines of the output, if more than the grid "
                                                 "needs.")
    ncoverlap: int = Field(-1, description="Columns two neighbours share; negative, the gap "
                                           "between them.")
    nloverlap: int = Field(-1, description="Lines two neighbours share; negative, the gap "
                                           "between them.")
    opixtype: Literal["short", "ushort", "int", "long", "real", "double"] = Field(
        "real", description="The output's pixel type.")
    ovalue: float = Field(0.0, description="The value where there is no image.")
    verbose: bool = Field(True, description="Say where each image went.")


@register
class Imtile(Task[ImtileParams]):
    """IRAF's imtile, from images/imutil/src/t_imtile.x: irmosaic's grid with no database.
    Checked pixel for pixel against IRAF 2.18."""

    name = "imtile"
    package = "imutil"
    description = "Put images side by side on a grid, in one image."
    Params = ImtileParams

    def plan(self, params: ImtileParams) -> list[Step]:
        steps = []
        if params.median_section:
            steps.append(Step("median", params.median_section
                              + (", taken off" if params.subtract else ""),
                              why=WHY["median"]))
        return [*steps, Step("place", f"{params.nctile} x {params.nltile}, from "
                             f"{params.start_tile} by "
                             + ("row" if params.row_order else "column")
                             + (", raster" if params.raster_order else ""), why=WHY["tile"]),
                Step("write", params.output)]

    def execute(self, params: ImtileParams) -> TaskResult:
        from astropy.io import fits

        from ..core import images, mef, odrecords

        given = [pair for token in images.split_list(params.input)
                 for pair in images.named(token)]
        frames = []
        for _, spec in given:
            data, _, var, quality = mef.load(spec)
            frames.append((images.as_type(data, "double" if params.opixtype == "double"
                                          else "real"), var, quality))
        places, missing = params.nctile * params.nltile, set()
        if params.missing_input.strip():
            triples, _ = odrecords.decode_ranges(params.missing_input)
            missing = {n for a, b, s in triples for n in range(a, min(b, places) + 1, s)}
        if params.subtract and not params.median_section:
            advice.fail("--subtract takes off a median, and none is measured",
                        "say where with --median-section; '[]' is the whole image")
        grid = SimpleNamespace(
            median_section=params.median_section, subtract=params.subtract,
            trim_section=params.trim_section, raster=params.raster_order,
            direction="row" if params.row_order else "column")
        out, var, quality, _, said = _place(
            frames, [name for name, _ in given], params.output, grid, params.nctile,
            params.nltile, params.start_tile, params.ovalue, missing,
            (params.ncoverlap, params.nloverlap), (params.ncols, params.nlines),
            options=("--missing-input", "--ncoverlap", "--nloverlap"))
        out, warnings = _fitted(out, params.opixtype, params.output)
        written, notes = _save(_target(params.output), out, fits.Header(), var, quality,
                               params, f"imtile: {len(frames)} images, {params.nctile} x "
                                       f"{params.nltile}", params.opixtype)
        steps = self.plan(params)
        steps[-2].measured = {"size": " x ".join(map(str, out.shape[::-1]))}
        return TaskResult(outputs=written, steps=steps, warnings=[*warnings, *notes],
                          data={"text": said} if params.verbose else {"images": len(frames)})
