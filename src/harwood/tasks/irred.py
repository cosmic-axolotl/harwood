"""irred: imred.irred, frames of an infrared array.

``irlincor``   the array's non-linearity taken out, by a polynomial
``flatten``    images divided by a flat field (imred.generic)
``bscale``     an image less a zero point, over a scale (proto)
``irmosaic``   frames side by side on a grid (nproto)
``mosproc``    all of it at once: sky, flat, and the grid

An infrared sky is brighter than what is looked for and changes in minutes, so one takes many
short frames, moving the telescope between them. Each pixel then sees the sky most of the
time, and the median of the frames is the sky.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult, format_field, uncertainty_field
from .imgeom import PIXTYPE, _type

WHY = {
    "linear": "An infrared pixel fills up as charge collects in it, and each new electron "
              "counts a little less than the one before. The polynomial, measured from "
              "exposures of a steady lamp, gives back what is missing. It works on the counts "
              "as they were read, so it goes before the sky and the flat.",
    "scale": "The zero point is taken off, then the scale divides. With the mode or the "
             "median as scale a frame of sky becomes a flat field with a level of 1.",
    "sample": "The statistics come from a sample, one pixel in every --step along each axis: "
              "enough for a level, and fast.",
    "flatten": "Each pixel answers to light in its own measure; the flat field is that "
               "measure, and dividing by it makes them alike.",
    "low": "A pixel that is almost dead in the flat would become a huge number. Those at or "
           "below --minflat count as 1, and keep their own value.",
    "grid": "The frames go side by side in the order they were taken, to be looked at "
            "together or put in register. No pixel is resampled, and the grid has no world "
            "coordinates: neighbours in it are not neighbours in the sky.",
    "database": "The database says where each frame went and what was taken off it: iralign, "
                "irmatch1d and irmatch2d start from it.",
    "median": "The median of each frame says its sky level; taking it off puts frames with "
              "different skies on one level.",
    "sky": "The telescope moved between frames and the sky did not: the median of the "
           "frames, scaled by their exposure times, has the sky and none of the objects. "
           "Leave out with --exclude the frames where an object fills the field.",
    "sky given": "The same sky frame goes from every image.",
    "sky flat": "The sky lights the whole array evenly, so the sky frame over its mode is a "
                "flat field.",
    "turn": "The lines become columns before the frames are placed.",
}

INPUT = "Images. Lists, globs and sections expand."


def _target(name: str, option: str = "output") -> Path:
    from .imfit import _output

    path, section = _output(name)
    if section:
        advice.fail(f"{name}: an output takes no image section",
                    f"give the image's name alone in --{option}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _lists(inputs: str, outputs: str):
    from .imfit import _pairs

    return _pairs([inputs], [outputs])


def _whole(spec):
    """The image a spec names, its section aside."""
    from ..core import images

    return images.ImageSpec(spec.path, spec.extension)


def _real(spec):
    """An image as IMIO gives it in real, its header, its variance and its DQ."""
    import numpy as np

    from ..core import mef

    data, header, var, quality = mef.load(spec)
    return np.asarray(data, np.float32), header, var, quality


def _save(path, data, header, var, quality, params, line: str, pixtype: str = "real"):
    from ..core import images, mef, provenance

    for key in ("BSCALE", "BZERO"):
        header.remove(key, ignore_missing=True)
    provenance.stamp_header(header, [line])
    return mef.save(path, images.as_type(data, pixtype), header, var, quality,
                    params.uncertainty, params.format, keep_type=True)


class IrlincorParams(TaskParams):
    input: str = Field(..., description=INPUT)
    output: str = Field(..., description="One image for each input; the input's own name "
                                         "writes over it.")
    section: str = Field("", description="Correct only this part, as '[1:128,*]'; the rest "
                                         "is copied. Empty: the whole image.")
    coeff1: float = Field(1.0, description="The constant term of the correction.")
    coeff2: float = Field(0.0, description="The term in counts / --maxadu.")
    coeff3: float = Field(0.0, description="The term in (counts / --maxadu) squared.")
    maxadu: float = Field(32767.0, gt=0, description="The counts the coefficients are "
                                                     "normalised to. IRAF's is always 32767.")
    uncertainty: Literal["VAR", "ERR", "UNCERT"] = uncertainty_field()
    format: Literal["harwood", "iraf"] = format_field()


@register
class Irlincor(Task[IrlincorParams]):
    """IRAF's irlincor, from noao/imred/irred/t_irlincor.x: computed in real and written in
    the input's pixel type. Checked pixel for pixel against IRAF 2.18."""

    name = "irlincor"
    package = "irred"
    description = "Correct an infrared array's frames for non-linearity."
    Params = IrlincorParams

    def plan(self, params: IrlincorParams) -> list[Step]:
        return [Step("correct", f"counts x ({params.coeff1:g} + {params.coeff2:g} x + "
                                f"{params.coeff3:g} x^2), x = counts / {params.maxadu:g}"
                     + (f", in {params.section}" if params.section else ""),
                     why=WHY["linear"]),
                Step("write", params.output)]

    def execute(self, params: IrlincorParams) -> TaskResult:
        import numpy as np

        from ..core import mef, pixels

        specs, given, outs = _lists(params.input, params.output)
        written, warnings, rows = [], [], []
        a, b, c = (np.float32(v) for v in (params.coeff1, params.coeff2, params.coeff3))
        for spec, name, output in zip(specs, given, outs, strict=True):
            kind = _type(spec)
            full, header, var, quality = mef.load(spec)
            data = np.asarray(full, np.float32)
            cut = pixels.parse_section(params.section.strip().strip("[]"), data.shape) \
                if params.section.strip() else (Ellipsis,)
            part = data[cut]
            x = part / np.float32(params.maxadu)
            power = x * x
            new = part * (a + x * b + power * c)
            out = np.array(full)
            out[cut] = new
            if var is not None:
                var = np.array(var)
                var[cut] *= (a + 2 * x * b + 3 * power * c) ** 2
            top = float(np.nanmax(x)) if x.size else 0.0
            if top > 1:
                warnings.append(advice.warn(
                    f"{name} has counts up to {top * params.maxadu:.6g}, beyond the "
                    f"{params.maxadu:g} the coefficients are normalised to",
                    "check that the coefficients were measured with this --maxadu, and up "
                    "to these counts"))
            files, notes = _save(_target(output), out, header, var, quality, params,
                                 f"irlincor: {params.coeff1:g} {params.coeff2:g} "
                                 f"{params.coeff3:g} over {params.maxadu:g}"
                                 + (f" in {params.section}" if params.section else ""), kind)
            written += files
            warnings += [n for n in notes if n not in warnings]
            rows.append({"input": name, "output": output,
                         "largest change": float(np.nanmax(np.abs(new - part)))
                         if part.size else 0.0})
        return TaskResult(outputs=written, steps=self.plan(params), data={"rows": rows},
                          warnings=warnings, history=[f"irlincor: {len(rows)} image(s)"])


class BscaleParams(TaskParams):
    input: str = Field(..., description=INPUT)
    output: str = Field(..., description="One image for each input; the input's own name "
                                         "writes over it.")
    bzero: str = Field("0.", description="The zero point: a number, or mean, median or mode.")
    bscale: str = Field("1.", description="The scale: a number, or mean, median or mode.")
    section: str = Field("", description="Where the statistics are measured. An axis named "
                                         "here is sampled whole, or by a step of its own: "
                                         "'[1:100:2,*]'.")
    step: int = Field(10, ge=1, description="Sample one pixel in this many along each axis "
                                            "that --section does not name.")
    lower: float | None = Field(None, description="Leave pixels below this out of the "
                                                  "statistics. Empty is IRAF's INDEF.")
    upper: float | None = Field(None, description="Leave pixels above this out of the "
                                                  "statistics. Empty is IRAF's INDEF.")
    verbose: bool = Field(True, description="Print what was measured.")
    uncertainty: Literal["VAR", "ERR", "UNCERT"] = uncertainty_field()
    format: Literal["harwood", "iraf"] = format_field()


def _level(text: str, option: str) -> str | float:
    """bzero and bscale: a statistic, shortened as IRAF lets it be, or a number."""
    word = text.strip().lower()
    found = [name for name in ("mean", "median", "mode") if word and name.startswith(word)]
    if word in found or len(found) == 1:
        return word if word in found else found[0]
    try:
        return float(word)
    except ValueError:
        advice.fail(f"Invalid `{option}' parameter: {text!r}",
                    "give a number, or mean, median or mode")


def _scale(data, params, name: str, output: str):
    """One image scaled: its pixels, the zero point, the scale and what verbose prints."""
    from ..core import bscale, iraffmt

    levels = _level(params.bzero, "bzero"), _level(params.bscale, "bscale")
    stats = None
    if any(isinstance(level, str) for level in levels):
        stats = bscale.statistics(data, params.section, params.step, params.lower,
                                  params.upper)
    zero, scale = (getattr(stats, v) if isinstance(v, str) else v for v in levels)
    if scale == 0:
        advice.fail(f"{name}: the scale is 0", "give another --bscale, or another --section "
                                               "to measure it in")

    def g(value):
        import numpy as np

        return "INDEF" if value is None else iraffmt.g(float(np.float32(value)))

    said = [f"{name} -> {output}  using bzero: {g(zero)}  and bscale: {g(scale)}"]
    if stats:
        said.append(f"    mean: {g(stats.mean)}  median: {g(stats.median)}  "
                    f"mode: {g(stats.mode)}      upper: {g(params.upper)}  "
                    f"lower: {g(params.lower)}")
    return bscale.scale(data, zero, scale), zero, scale, said


@register
class Bscale(Task[BscaleParams]):
    """IRAF's bscale, from pkg/proto/t_bscale.x. Checked pixel for pixel against IRAF 2.18."""

    name = "bscale"
    package = "proto"
    description = "Take a zero point off images and divide them by a scale."
    Params = BscaleParams

    def plan(self, params: BscaleParams) -> list[Step]:
        steps = []
        if any(isinstance(_level(v, k), str) for v, k in ((params.bzero, "bzero"),
                                                          (params.bscale, "bscale"))):
            steps.append(Step("sample", params.section or f"one pixel in {params.step} "
                                                          "along each axis",
                              why=WHY["sample"]))
        return [*steps, Step("scale", f"(image - {params.bzero}) / {params.bscale}",
                             why=WHY["scale"]),
                Step("write", params.output)]

    def execute(self, params: BscaleParams) -> TaskResult:
        import numpy as np

        from ..core import mef

        specs, given, outs = _lists(params.input, params.output)
        written, warnings, rows, text = [], [], [], []
        for spec, name, output in zip(specs, given, outs, strict=True):
            kind = _type(spec)
            data, header, var, quality = mef.load(spec)
            if kind != "double":
                data = data.astype(np.float32)
            out, zero, scale, said = _scale(data, params, name, output)
            if var is not None:
                var = var / float(scale) ** 2
            files, notes = _save(_target(output), out, header, var, quality, params,
                                 f"bscale: ({name} - {zero:g}) / {scale:g}", kind)
            written += files
            warnings += [n for n in notes if n not in warnings]
            text += said
            rows.append({"input": name, "output": output, "bzero": zero, "bscale": scale})
            if kind in ("short", "ushort", "int") and np.ptp(out) < 100:
                warnings.append(advice.warn(
                    f"{output} is stored in whole numbers, as {name} is, and its values "
                    f"span only {np.ptp(out):.3g}: the fractions are lost",
                    "make the input real first (imcopy --pixtype real)"))
        return TaskResult(outputs=written, steps=self.plan(params), warnings=warnings,
                          data={"text": text} if params.verbose else {"rows": rows},
                          history=[f"bscale: {len(rows)} image(s)"])


class FlattenParams(TaskParams):
    images: str = Field(..., description="Images to divide. Lists, globs and sections "
                                         "expand.")
    flatfield: str = Field(..., description="The flat field.")
    output: str = Field(
        "", description="Where to write: a name for one image, a,b,c or @list one per "
                        "image, %old%new%, a directory (ending in /) or a prefix. Left "
                        "out, this run's own directory. IRAF writes over the images; name "
                        "them to do the same.")
    minflat: float | None = Field(None, description="Where the flat is this or less, divide "
                                                    "by 1. Empty is IRAF's INDEF: divide by "
                                                    "the flat everywhere.")
    pixtype: PIXTYPE = Field("real", description="The output's pixel type.")
    logfile: str = Field("", description="Append IRAF's log of the run to this file.")
    uncertainty: Literal["VAR", "ERR", "UNCERT"] = uncertainty_field()
    format: Literal["harwood", "iraf"] = format_field()


def _divide(data, flat, minflat):
    """imarith's division in real, 0 where the flat is 0, and imreplace's floor before it.
    Returns the divisor too, 1 where nothing was divided."""
    import numpy as np

    flat = np.asarray(flat, np.float32)
    if minflat is not None:
        flat = np.where(flat <= np.float32(minflat), np.float32(1), flat)
    good = flat != 0
    out = np.zeros(np.broadcast_shapes(data.shape, flat.shape), np.float32)
    np.divide(data, flat, out=out, where=good)
    return out, np.where(good, flat, np.float32(1)), good


@register
class Flatten(Task[FlattenParams]):
    """IRAF's flatten, noao/imred/generic/flatten.cl: imarith's division by the flat.
    Checked pixel for pixel against IRAF 2.18."""

    name = "flatten"
    package = "generic"
    description = "Divide images by a flat field."
    Params = FlattenParams

    def plan(self, params: FlattenParams) -> list[Step]:
        steps = []
        if params.minflat is not None:
            steps.append(Step("floor", f"flat <= {params.minflat:g} becomes 1",
                              why=WHY["low"]))
        return [*steps, Step("divide", f"{params.images} / {params.flatfield}",
                             why=WHY["flatten"]),
                Step("write", params.output or "this run's directory")]

    def execute(self, params: FlattenParams) -> TaskResult:
        import numpy as np

        from ..core import dq, images, iraffmt, output
        from .crutil import _destination, _named

        specs = images.expand(params.images)
        if not specs:
            advice.fail(f"'{params.images}' matches no image", "check the name",
                        FileNotFoundError)
        flat, _, flat_var, flat_quality = _real(params.flatfield)
        named = _named(params.output, specs)
        written, warnings, rows = [], [], []
        log = [iraffmt.cnvtime(), "  FLATTEN: Flatten images."]
        if params.minflat is not None:
            log.append(f"  Minimum flat field value = {params.minflat:g}")
        for spec in specs:
            data, header, var, quality = _real(spec)
            if data.shape[-flat.ndim:] != flat.shape:
                advice.fail(f"{spec} and {params.flatfield} have different sizes: "
                            f"{data.shape[::-1]} and {flat.shape[::-1]}",
                            "trim both to the same section")
            out, by, good = _divide(data, flat, params.minflat)
            if var is not None and flat_var is not None:
                changed = by != flat
                var = np.where(good, var / by ** 2
                               + np.where(changed, 0, out ** 2 * flat_var / by ** 2), 0)
            else:
                var = None
            quality = quality | flat_quality | np.where(good, 0, dq.NO_DATA).astype(dq.DTYPE)
            destination = named.get(str(spec.path)) or _destination(
                params.output, images.strip_suffix(Path(spec.path).name), ".fits", spec,
                output)
            files, notes = _save(_target(str(destination)), out, header, var, quality, params,
                                 f"flatten: {spec} / {params.flatfield}",
                                 params.pixtype or "real")
            written += files
            warnings += [n for n in notes if n not in warnings]
            rows.append({"image": str(spec), "divided by 0": int(np.count_nonzero(~good))})
            log += [iraffmt.cnvtime(), f"  Flatten {images.strip_suffix(str(spec))} with "
                                       f"{images.strip_suffix(params.flatfield)}."]
        log += [iraffmt.cnvtime(), "  FLATTEN: Done."]
        if params.logfile:
            with open(params.logfile, "a", encoding="utf-8") as handle:
                handle.write("\n".join(log) + "\n")
        return TaskResult(outputs=written, steps=self.plan(params), data={"rows": rows},
                          warnings=warnings, history=[f"flatten: {len(rows)} image(s)"])


class _GridFields(TaskParams):
    """Where the frames go: irmosaic's, and mosproc's."""

    trim_section: str = Field("[*,*]", description="The part of each frame that is placed; "
                                                   "'[*,-*]' turns it upside down.")
    direction: Literal["row", "column"] = Field(
        "row", description="The frames follow one another along the rows, or up the columns.")
    raster: bool = Field(False, description="Each row (or column) starts at the side where "
                                            "the last one ended, instead of going back.")
    median_section: str = Field("", description="Measure the median of each frame here. "
                                                "Empty: no median.")
    subtract: bool = Field(False, description="Take its median off each frame.")
    uncertainty: Literal["VAR", "ERR", "UNCERT"] = uncertainty_field()
    format: Literal["harwood", "iraf"] = format_field()


class IrmosaicParams(_GridFields):
    input: str = Field(..., description="The frames, in the order they were taken. Lists, "
                                        "globs and sections expand.",
                       json_schema_extra={"positional": True})
    output: str = Field(..., description="The mosaic.", json_schema_extra={"positional": True})
    database: str = Field(..., description="The text file that says where each frame went; "
                                           "a new record is added to one that exists.",
                          json_schema_extra={"positional": True})
    nxsub: int = Field(..., ge=1, description="Frames along x.",
                       json_schema_extra={"positional": True})
    nysub: int = Field(..., ge=1, description="Frames along y.",
                       json_schema_extra={"positional": True})
    null_input: str = Field("", description="Places on the grid with no frame, by their turn: "
                                            "'3,7-9'.")
    corner: Literal["ll", "lr", "ul", "ur"] = Field(
        "ll", description="Where the first frame goes: lower or upper, left or right.")
    nimcols: int | None = Field(None, description="Columns of the output, if more than the "
                                                  "grid needs.")
    nimrows: int | None = Field(None, description="Lines of the output, if more than the "
                                                  "grid needs.")
    nxoverlap: int = Field(-1, description="Columns two neighbours share; negative, the gap "
                                           "between them.")
    nyoverlap: int = Field(-1, description="Lines two neighbours share; negative, the gap "
                                           "between them.")
    pixtype: PIXTYPE = Field("real", description="The output's pixel type (IRAF's opixtype).")
    oval: float = Field(0.0, description="The value where there is no frame.")
    verbose: bool = Field(True, description="Say where each frame went.")


def _place(frames, names, output: str, params, nx: int, ny: int, corner: str, oval: float,
           missing=(), overlap=(-1, -1), size=(None, None),
           options=("--null-input", "--nxoverlap", "--nyoverlap")):
    """The mosaic of (pixels, variance, DQ) frames: its pixels, variance and DQ, the
    database's record and what verbose prints."""
    import numpy as np

    from ..core import dq, irmosaic, pixels

    if len(frames) + len(missing) != nx * ny:
        advice.fail(f"The number of input images is not equal to nxsub * nysub: "
                    f"{len(frames)} images, {len(missing)} places left empty, and a grid of "
                    f"{nx} x {ny}",
                    f"change the grid, or name the places with no frame in {options[0]}")

    def cut(array, text):
        inside = text.strip().strip("[]")
        return array[pixels.parse_section(inside, array.shape)] if inside else array

    placed, every, medians = [], [], []
    turn = iter(zip(frames, names, strict=True))
    shape = None
    for number in range(1, nx * ny + 1):
        if number in missing:
            placed.append((None, None, None))
            every.append("nullimage")
            medians.append(np.float32(oval) if params.median_section else None)
            continue
        (data, var, quality), name = next(turn)
        if data.ndim != 2:
            advice.fail(f"{name} is not a 2-D image", "take one plane of it, with a section")
        medians.append(irmosaic.median(cut(data, params.median_section))
                       if params.median_section else None)
        trimmed = tuple(None if a is None else cut(a, params.trim_section)
                        for a in (data, var, quality))
        if shape not in (None, trimmed[0].shape):
            advice.fail(f"{name} is {trimmed[0].shape[1]} x {trimmed[0].shape[0]} pixels, "
                        f"and the first frame {shape[1]} x {shape[0]}",
                        "all the frames of a mosaic have one size: cut them with "
                        "--trim-section")
        shape = trimmed[0].shape
        placed.append(trimmed)
        every.append(f"{name}{params.trim_section}")
    if shape is None:
        advice.fail("there is no frame to place", "give at least one image")
    if overlap[0] >= shape[1] or overlap[1] >= shape[0]:
        advice.fail(f"frames of {shape[1]} x {shape[0]} pixels cannot overlap by "
                    f"{overlap[0]} x {overlap[1]}",
                    f"give a smaller {options[1]} and {options[2]}")
    grid = irmosaic.layout(nx, ny, shape[1], shape[0], corner, params.direction == "column",
                           params.raster, *overlap, *size)
    subtract = bool(params.subtract and params.median_section)
    sky = [level if subtract and frame[0] is not None else np.float32(0)
           for frame, level in zip(placed, medians, strict=True)]
    out = irmosaic.mosaic(grid, [None if d is None else d - s
                                 for (d, _, _), s in zip(placed, sky, strict=True)], oval)
    known = all(v is not None for d, v, _ in placed if d is not None)
    var = irmosaic.mosaic(grid, [v for _, v, _ in placed], 0.0) if known else None
    quality = irmosaic.mosaic(grid, [q for _, _, q in placed], dq.NO_DATA, dq.DTYPE)
    record, said = irmosaic.record(grid, every, output, medians, subtract,
                                   params.trim_section, params.median_section, oval)
    return out, var, quality, record, said


def _append(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def _grid_step(params, nx: int, ny: int, corner: str) -> list[Step]:
    steps = []
    if params.median_section:
        steps.append(Step("median", params.median_section
                          + (", taken off" if params.subtract else ""), why=WHY["median"]))
    return [*steps, Step("place", f"{nx} x {ny}, from {corner} by {params.direction}"
                         + (", raster" if params.raster else ""), why=WHY["grid"])]


@register
class Irmosaic(Task[IrmosaicParams]):
    """IRAF's irmosaic, from noao/nproto/ir/t_irmosaic.x. Checked pixel for pixel, and its
    database line for line, against IRAF 2.18."""

    name = "irmosaic"
    package = "nproto"
    description = "Put frames side by side on a grid, in the order they were taken."
    Params = IrmosaicParams

    def plan(self, params: IrmosaicParams) -> list[Step]:
        return [*_grid_step(params, params.nxsub, params.nysub, params.corner),
                Step("write", f"{params.output} and {params.database}", why=WHY["database"])]

    def execute(self, params: IrmosaicParams) -> TaskResult:
        from astropy.io import fits

        from ..core import images, odrecords

        given = [pair for token in images.split_list(params.input)
                 for pair in images.named(token)]
        frames = []
        for _, spec in given:
            data, _, var, quality = _real(spec)
            frames.append((data, var, quality))
        missing = set()
        if params.null_input.strip():
            triples, _ = odrecords.decode_ranges(params.null_input)
            missing = {n for a, b, s in triples
                       for n in range(a, min(b, params.nxsub * params.nysub) + 1, s)}
        out, var, quality, record, said = _place(
            frames, [name for name, _ in given], params.output, params, params.nxsub,
            params.nysub, params.corner, params.oval, missing,
            (params.nxoverlap, params.nyoverlap), (params.nimcols, params.nimrows))
        written, warnings = _save(_target(params.output), out, fits.Header(), var, quality,
                                  params, f"irmosaic: {len(frames)} frames, "
                                          f"{params.nxsub} x {params.nysub}",
                                  params.pixtype or "real")
        database = Path(params.database)
        _append(database, record)
        return TaskResult(outputs=[*written, database], steps=self.plan(params),
                          warnings=warnings,
                          data={"text": said} if params.verbose else {"images": len(frames)},
                          history=[f"irmosaic: {len(frames)} frames"])


class MosprocParams(_GridFields):
    input: str = Field(..., description="The frames, in the order they were taken. Lists, "
                                        "globs and sections expand.",
                       json_schema_extra={"positional": True})
    output: str = Field(..., description="The mosaic. The sky, the flat field and the "
                                         "database take their names from it.",
                        json_schema_extra={"positional": True})
    nxsub: int = Field(8, ge=1, description="Frames along x.",
                       json_schema_extra={"positional": True})
    nysub: int = Field(8, ge=1, description="Frames along y.",
                       json_schema_extra={"positional": True})
    skysubtract: bool = Field(True, description="Take the sky off the frames.")
    sky: str = Field("", description="The sky frame. Empty: the median of the frames, "
                                     "written as OUTPUT.sky.")
    exclude: str = Field("", description="Frames left out of that median, by their turn: "
                                         "'1,3-5'.")
    expname: str = Field("EXPTIME", description="The header's exposure time, which scales "
                                                "the frames for the median.")
    flatten: bool = Field(True, description="Divide the frames by a flat field.")
    flat: str = Field("", description="The flat field. Empty: the sky frame over its mode, "
                                      "written as OUTPUT.norm.")
    transpose: bool = Field(False, description="Turn lines into columns before placing the "
                                               "frames.")
    corner: Literal["ll", "lr", "ul", "ur"] = Field(
        "lr", description="Where the first frame goes: lower or upper, left or right.")
    oval: float = Field(-1.0, description="The value where there is no frame.")
    delete: bool = Field(True, description="Keep no processed frames. --no-delete writes "
                                           "each one as NAME.red.")


@register
class Mosproc(Task[MosprocParams]):
    """IRAF's mosproc, noao/imred/irred/mosproc.cl. In IRAF 2.18 it stops when it has to make
    the sky (it asks imcombine for a parameter that is gone); this is what its script does
    once that is mended, pixel for pixel."""

    name = "mosproc"
    package = "irred"
    description = "Sky-subtract, flatten and lay out infrared frames for a quick look."
    Params = MosprocParams

    def plan(self, params: MosprocParams) -> list[Step]:
        steps, out = [], params.output
        if params.skysubtract and params.sky:
            steps.append(Step("sky", params.sky, why=WHY["sky given"]))
        elif params.skysubtract:
            steps.append(Step("sky", f"the median of the frames -> {out}.sky"
                              + (f", without {params.exclude}" if params.exclude else ""),
                              why=WHY["sky"]))
        if params.flatten and params.flat:
            steps.append(Step("flatten", params.flat, why=WHY["flatten"]))
        elif params.flatten and params.skysubtract:
            steps.append(Step("flatten", f"the sky over its mode -> {out}.norm",
                              why=WHY["sky flat"]))
        if params.transpose:
            steps.append(Step("transpose", "each frame", why=WHY["turn"]))
        return [*steps, *_grid_step(params, params.nxsub, params.nysub, params.corner),
                Step("write", f"{out} and its database", why=WHY["database"])]

    def _sky(self, params, specs, headers, path: Path):
        """imcombine's median, each frame scaled to the first one's exposure."""
        from ..core import odrecords
        from .imcombine import ImCombine, ImCombineParams

        left_out = set()
        if params.exclude.strip():
            triples, _ = odrecords.decode_ranges(params.exclude)
            left_out = {n for a, b, s in triples for n in range(a, min(b, len(specs)) + 1, s)}
        used = [str(s) for n, s in enumerate(specs, 1) if n not in left_out]
        if not used:
            advice.fail(f"--exclude {params.exclude} leaves no frame for the sky",
                        "leave some in, or give a sky frame in --sky")
        times = [h.get(params.expname) for h in headers]
        timed = all(t for t in times)
        result = ImCombine().execute(ImCombineParams(
            input=used, output=path, combine="median", reject="none", blank=-1.0,
            scale="exposure" if timed else "none", exposure_key=params.expname,
            uncertainty=params.uncertainty, format=params.format))
        notes = list(result.warnings)
        if not timed:
            notes.append(advice.warn(
                f"not every frame has {params.expname} in its header: the sky is their "
                "median with no scaling",
                "name the exposure time's keyword in --expname, if the times differ"))
        elif len({float(t) for t in times}) > 1:
            notes.append(advice.warn(
                "the frames have different exposure times, and the sky has the level of the "
                "first one that made it: it is right only for frames with that time",
                "run mosproc on the frames of each exposure time apart"))
        return result.outputs, notes, len(used)

    def execute(self, params: MosprocParams) -> TaskResult:
        import numpy as np
        from astropy.io import fits

        from ..core import bscale, images

        given = [pair for token in images.split_list(params.input)
                 for pair in images.named(token)]
        names = [images.strip_suffix(name) if spec.path.suffix == ".fits" and not spec.section
                 else name for name, spec in given]
        specs = [spec for _, spec in given]
        if len(specs) != params.nxsub * params.nysub:
            advice.fail(f"The number of input images is not equal to nxsub * nysub: "
                        f"{len(specs)} images, 0 places left empty, and a grid of "
                        f"{params.nxsub} x {params.nysub}",
                        "give NXSUB and NYSUB, the frames along x and along y")
        target = _target(params.output)
        base = images.strip_suffix(str(target))
        loaded = [_real(spec) for spec in specs]
        headers = [header for _, header, _, _ in loaded]
        frames = [(data, var, quality) for data, _, var, quality in loaded]
        outputs, warnings, text = [], [], []

        def check(array, name):
            for frame, spec in zip(frames, specs, strict=True):
                if frame[0].shape != array.shape:
                    advice.fail(f"{spec} and {name} have different sizes: "
                                f"{frame[0].shape[::-1]} and {array.shape[::-1]}",
                                "trim them to the same section")

        def save(path, data, header, var, quality, line):
            files, notes = _save(path, data, header, var, quality, params, line)
            outputs.extend(files)
            warnings.extend(n for n in notes if n not in warnings)

        sky = None
        if params.skysubtract:
            if params.sky:
                name = params.sky
            else:
                name = f"{base}.sky.fits"
                files, notes, used = self._sky(params, specs, headers, Path(name))
                outputs += files
                warnings += notes
                text.append(f"sky: the median of {used} frames -> {name}")
            sky, sky_header, sky_var, sky_quality = _real(name)
            check(sky, name)
            frames = [(d - sky, None if v is None or sky_var is None else v + sky_var,
                       q | sky_quality) for d, v, q in frames]
        if params.flatten and (params.flat or sky is not None):
            if params.flat:
                name = params.flat
                flat, _, _, flat_quality = _real(name)
                check(flat, name)
            else:
                name = f"{base}.norm.fits"
                mode = bscale.statistics(sky).mode
                if not mode > 0:
                    advice.fail(f"the mode of the sky is {mode:g}: it cannot be a flat field",
                                "give a flat field in --flat, or leave it out with "
                                "--no-flatten")
                flat, flat_quality = bscale.scale(sky, 0.0, mode), sky_quality
                save(Path(name), flat, sky_header,
                     None if sky_var is None else sky_var / mode ** 2, sky_quality,
                     f"mosproc: the sky over its mode, {mode:g}")
                text.append(f"flat: the sky over its mode, {mode:g} -> {name}")
            done = []
            for data, var, quality in frames:
                out, by, _ = _divide(data, flat, None)
                done.append((out, None if var is None else var / by ** 2,
                             quality | flat_quality))
            frames = done
        if params.transpose:
            frames = [tuple(None if a is None else a.T for a in frame) for frame in frames]
        if not params.delete:
            from ..core import im3dtran

            for spec, header, (data, var, quality) in zip(specs, headers, frames,
                                                          strict=True):
                if params.transpose:
                    im3dtran.wcs(header.copy(), header, (2, 1))
                save(Path(f"{images.strip_suffix(str(spec.path))}.red.fits"),
                     np.ascontiguousarray(data), header, var, quality,
                     f"mosproc: {self._done(params)}")
        name = images.strip_suffix(params.output)
        out, var, quality, record, said = _place(
            frames, [f"{n}.red" for n in names], name, params, params.nxsub, params.nysub,
            params.corner, params.oval)
        save(target, out, fits.Header(), var, quality,
             f"mosproc: {len(frames)} frames, {params.nxsub} x {params.nysub}; "
             f"{self._done(params)}")
        database = target.with_name(f"db{Path(name).name}")
        _append(database, record)
        return TaskResult(outputs=[*outputs, database], steps=self.plan(params),
                          warnings=warnings, data={"text": text + said},
                          history=[f"mosproc: {len(frames)} frames"])

    @staticmethod
    def _done(params) -> str:
        """What was done to each frame, for the headers."""
        done = []
        if params.skysubtract:
            done.append(f"sky {params.sky or 'their median'}")
        if params.flatten and (params.flat or params.skysubtract):
            done.append(f"flat {params.flat or 'the sky'}")
        if params.transpose:
            done.append("transposed")
        return ", ".join(done) or "as read"
