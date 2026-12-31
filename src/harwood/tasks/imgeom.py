"""imgeom: images put together and turned about, the pixels not resampled.

``imjoin``     images end to end along an axis (images.imutil in IRAF)
``im3dtran``   a cube's axes in another order
``imtranspose``  an image's lines made columns
``blkavg``     blocks of pixels averaged or added into one
``blkrep``     each pixel repeated into a block

and resampled:

``magnify``    an image enlarged or reduced
``shiftlines`` every line shifted by the same amount
``rotate``, ``imlintran``  geotran without a database
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult, format_field, uncertainty_field

PIXTYPE = Literal["", "short", "ushort", "int", "long", "real", "double"]

WHY = {
    "join": "The images must have the same number of axes and the same size on every axis "
            "but the one they are joined on: nothing is padded or resampled. The pixels are "
            "stored in the type that holds them all -- short, ushort, int, real, double, in "
            "that order -- unless --pixtype names one.",
    "joined wcs": "The header, and so the world coordinates, are the first image's. They are "
                  "right for its own pixels, and beyond them only if the next images carry "
                  "on where it ends.",
    "turn": "Each new axis is an old one: --new-x 3 puts the old z along x. The pixels are "
            "moved, not resampled, so nothing is lost and the inverse order undoes it.",
    "transpose": "Line j of the input is column j of the output. With a section that runs "
                 "backwards it is a quarter turn: '[*,-*]' turns the image "
                 "counterclockwise, '[-*,*]' clockwise.",
    "turned wcs": "The world coordinates go with the axes: reference pixel, CD matrix, the "
                  "axes' names, units and projections. The physical coordinates still say "
                  "which pixel of the input each one was.",
    "average": "Each block of pixels becomes one, their mean: the noise falls as the square "
               "root of the pixels in the block, and so does the detail. The blocks at the "
               "end of a line or a column may be cut short, and are the mean of what they "
               "have.",
    "sum": "Each block of pixels becomes one, their sum: the counts of a star are the same as "
           "before, on fewer pixels. The blocks at the end of a line or a column may be cut "
           "short, and hold less for it.",
    "repeat": "Each pixel becomes a block of pixels equal to it. Nothing is interpolated, so "
              "averaging the blocks gives the image back; the counts of a star grow with the "
              "block.",
    "scaled wcs": "The world coordinates follow: the centre of a pixel keeps its place in the "
                  "sky, and the pixel its new size.",
    "magnify": "The image is sampled again on a grid of another step, and the interpolant "
               "gives the values between the pixels. With fluxconserve each is multiplied by "
               "the area of the new pixel, so a star keeps its counts. Reducing an image "
               "this way looks at some pixels and skips others: drizzle, or blkavg, uses "
               "them all.",
    "shift lines": "Every line moves by the same amount, to the right when it is positive. A "
                   "whole number moves the pixels as they are; a fraction interpolates, "
                   "which mixes neighbours and makes the noise look smaller than it is.",
    "rotate": "The image is turned about its centre, or about xin, yin, counterclockwise when "
              "the angle is positive, and sampled again. The output has the input's size "
              "unless ncols and nlines say otherwise, so the corners are cut: 0 makes room "
              "for all of it.",
    "imlintran": "One linear change of coordinates: a rotation of each axis, a scale and an "
                 "origin. The scales are input pixels per output pixel, so a number below 1 "
                 "enlarges.",
}

#: What a task writes when nothing is asked for, by the type of the input.
AUTO = "auto"
WRITTEN = Literal["auto", "", "short", "ushort", "int", "long", "real", "double"]
INTERPOLANT = ("nearest, linear, poly3, poly5, spline3, sinc, lsinc or drizzle; a sinc's "
               "width goes with its name, sinc21, and drizzle's pixel fraction in brackets, "
               "drizzle[0.5].")


def _written() -> Any:
    return Field(AUTO, description="The output's pixel type. auto keeps real and double, and "
                                   "writes integers as real, so that no fraction is lost. "
                                   "Empty is IRAF's way: the input's type, fractions cut.")


def _kind(asked: str, kind: str, whole: str = "real") -> str:
    """The type to write: `whole` for integers left on auto."""
    if asked == AUTO:
        return kind if kind in ("real", "double") else whole
    return asked or kind


def _known_interpolant(value: str) -> str:
    from ..core import msi

    if not msi.msitype(value)[0]:
        raise ValueError(f"'{value}' is not an interpolant: use one of " + ", ".join(msi.TYPES)
                         + ", or sinc21, lsinc21, drizzle[0.5]")
    return value


def _left_out(spec, var, quality) -> list:
    """The planes a resampled image does not carry."""
    import numpy as np

    if var is None and not np.any(quality):
        return []
    return [advice.warn(
        f"{spec} has an uncertainty or flags, and the output has neither: interpolation "
        "mixes neighbouring pixels, and one variance a pixel no longer says what the noise "
        "is.",
        "measure errors on the image before it was resampled.")]


def _store(data, header, pixtype: str, target: Path) -> None:
    from astropy.io import fits

    from ..core import images

    for key in ("BSCALE", "BZERO"):
        header.remove(key, ignore_missing=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(images.as_type(data, pixtype), header).writeto(target, overwrite=True)


def _type(spec) -> str:
    """The IRAF pixel type of the image a spec names, its section aside."""
    from ..core import images

    if spec.path.suffix == ".pl":
        return "int"
    return images.iraf_type(images.read_header(images.ImageSpec(spec.path, spec.extension)))


class ImjoinParams(TaskParams):
    input: list[str] = Field(..., description="The images to join, in order. Lists, globs "
                                              "and sections expand.",
                             json_schema_extra={"positional": True})
    output: Path = Field(..., description="The image to write.",
                         json_schema_extra={"positional": True})
    join_dimension: int = Field(
        ..., ge=1, le=7, description="The axis they are joined along: 1 side by side, 2 one "
                                     "above the other, 3 in depth.",
        json_schema_extra={"positional": True})
    pixtype: PIXTYPE = Field("", description="The output's pixel type. Left out, the first "
                                             "of short, ushort, int, real and double that "
                                             "holds every input.")
    verbose: bool = Field(True, description="Say where each image went.")


@register
class Imjoin(Task[ImjoinParams]):
    name = "imjoin"
    package = "imutil"
    description = "Join images end to end along an axis."
    Params = ImjoinParams

    def plan(self, params: ImjoinParams) -> list[Step]:
        return [Step("join", f"{', '.join(params.input)} along axis {params.join_dimension}",
                     why=WHY["join"]),
                Step("write", str(params.output), why=WHY["joined wcs"])]

    def execute(self, params: ImjoinParams) -> TaskResult:
        import numpy as np

        from ..core import images, provenance

        axis = params.join_dimension
        order = ("short", "ushort", "int", "real", "double")
        parts, said, kind, first = [], [], "short", None
        for spec in images.expand(params.input):
            data, header = images.read(spec)
            if first is None:
                first = (spec, data.shape, header)
                if axis > data.ndim:
                    advice.fail(f"{spec} has {data.ndim} axes: it cannot be joined along "
                                f"axis {axis}",
                                "join along one of its axes; imstack piles images up in "
                                "a new one")
            elif data.ndim != len(first[1]):
                advice.fail(f"The input images have different dimensions: {first[0]} has "
                            f"{len(first[1])} axes and {spec} has {data.ndim}",
                            "join images with the same number of axes")
            else:
                for k, (a, b) in enumerate(zip(reversed(first[1]), reversed(data.shape),
                                               strict=True), 1):
                    if k != axis and a != b:
                        advice.fail(
                            f"The input images have unequal sizes in the non-join dimension: "
                            f"axis {k} is {a} pixels long in {first[0]} and {b} in {spec}",
                            "cut them to the same size with a section, as in "
                            "'image.fits[1:100,*]'")
            kind = max(kind, _type(spec), key=order.index)
            parts.append((spec, data))
        # Integers in a real image go through real, even into a double one, as in IRAF.
        dtype = np.float32 if kind == "real" else np.float64
        joined = np.concatenate([data.astype(dtype) for _, data in parts],
                                axis=parts[0][1].ndim - axis)
        header = first[2]
        provenance.stamp_header(header, ["imjoin: " + ", ".join(str(s) for s, _ in parts)
                                         + f" along axis {axis}"])
        target = params.output if params.output.suffix else Path(f"{params.output}.fits")
        _store(joined, header, params.pixtype or kind, target)
        at = 1
        for spec, data in parts:
            size = list(reversed(data.shape))
            where = [f"1:{n}" for n in size]
            where[axis - 1] = f"{at}:{at + size[axis - 1] - 1}"
            at += size[axis - 1]
            said.append(f"Join: {spec.path} size: {' X '.join(map(str, size))}  ->  "
                        f"{target}[{','.join(where)}]")
        return TaskResult(outputs=[target], steps=self.plan(params),
                          data={"text": said} if params.verbose else {"images": len(parts)})


class Im3dtranParams(TaskParams):
    input: str = Field(..., description="The cubes to turn. Lists, globs and sections "
                                        "expand.")
    output: str = Field(..., description="One cube for each input; the input's own name "
                                         "writes over it.")
    new_x: int = Field(3, ge=1, le=3, description="The old axis that becomes x.")
    new_y: int = Field(2, ge=1, le=3, description="The old axis that becomes y.")
    new_z: int = Field(1, ge=1, le=3, description="The old axis that becomes z.")
    verbose: bool = Field(True, description="Say what was turned into what.")


@register
class Im3dtran(Task[Im3dtranParams]):
    name = "im3dtran"
    package = "imgeom"
    description = "Put a cube's axes in another order."
    Params = Im3dtranParams

    def plan(self, params: Im3dtranParams) -> list[Step]:
        order = f"[{params.new_x}{params.new_y}{params.new_z}]"
        return [Step("turn", f"{params.input}, axes [123] into {order}", why=WHY["turn"]),
                Step("write", params.output, why=WHY["turned wcs"])]

    def execute(self, params: Im3dtranParams) -> TaskResult:
        from ..core import im3dtran, images, provenance

        order = (params.new_x, params.new_y, params.new_z)
        if sorted(order) != [1, 2, 3]:
            advice.fail(f"Invalid mapping of new_x, new_y, or new_z: {order}",
                        "each of 1, 2 and 3 must be used once, as in --new-x 2 --new-y 3 "
                        "--new-z 1")
        inputs = [pair for token in images.split_list(params.input)
                  for pair in images.named(token)]
        names = images.split_list(params.output)
        if len(names) == 1 and len(inputs) > 1 and Path(names[0]).is_dir():
            names = [str(Path(names[0]) / spec.path.name) for _, spec in inputs]
        if len(names) != len(inputs):
            advice.fail(f"Number of input and output images not the same: {len(inputs)} and "
                        f"{len(names)}", "give a name for each cube, separated by commas")
        said, outputs, warnings = [], [], []
        for (given, spec), name in zip(inputs, names, strict=True):
            said.append(f"Image: {given} axes: [123] -> Image: {name} axes: "
                        f"[{order[0]}{order[1]}{order[2]}]")
            data, header = images.read(spec)
            if data.ndim != 3:
                warnings.append(advice.warn(
                    f"{spec} is not 3D: it has {data.ndim} axes",
                    "imtranspose is IRAF's task for two; the others were turned"))
                continue
            source = header.copy()
            im3dtran.wcs(source, header, order)
            provenance.stamp_header(header, [
                f"im3dtran: {spec}, axes 123 -> {order[0]}{order[1]}{order[2]}"])
            target = Path(name) if Path(name).suffix else Path(f"{name}.fits")
            _store(im3dtran.transpose(data, order), header, _type(spec), target)
            outputs.append(target)
        return TaskResult(outputs=outputs, steps=self.plan(params), warnings=warnings,
                          data={"text": said} if params.verbose else {"images": len(outputs)})


class ImtransposeParams(TaskParams):
    input: str = Field(..., description="The images to transpose. Lists, globs and sections "
                                        "expand.")
    output: str = Field(..., description="One image for each input; the input's own name "
                                         "writes over it.")
    uncertainty: Literal["VAR", "ERR", "UNCERT"] = uncertainty_field()
    format: Literal["harwood", "iraf"] = format_field()


@register
class Imtranspose(Task[ImtransposeParams]):
    """IRAF's imtranspose, from images/imgeom/src/imtrans.gx: pixels and world system as
    IRAF 2.18's."""

    name = "imtranspose"
    package = "imgeom"
    description = "Transpose images: lines become columns."
    Params = ImtransposeParams

    def plan(self, params: ImtransposeParams) -> list[Step]:
        return [Step("transpose", params.input, why=WHY["transpose"]),
                Step("write", params.output, why=WHY["turned wcs"])]

    def execute(self, params: ImtransposeParams) -> TaskResult:
        import numpy as np

        from ..core import im3dtran, images, mef, provenance
        from .imfit import _output, _pairs

        specs, _, names = _pairs([params.input], [params.output])
        outputs, warnings = [], []

        def turned(array):
            return None if array is None else np.ascontiguousarray(np.swapaxes(array, -1, -2))

        for spec, name in zip(specs, names, strict=True):
            data, header, var, quality = mef.load(spec)
            if data.ndim < 2:
                advice.fail(f"{spec} has one axis: there is nothing to transpose",
                            "imtranspose is for images; a spectrum stays as it is")
            kind, source = _type(spec), header.copy()
            source.remove("NAXIS", ignore_missing=True)
            source.insert(0, ("NAXIS", data.ndim))
            im3dtran.wcs(source, header, (2, 1))
            for key in ("BSCALE", "BZERO"):
                header.remove(key, ignore_missing=True)
            provenance.stamp_header(header, [f"imtranspose: {spec}"])
            target, _ = _output(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            written, notes = mef.save(target, images.as_type(turned(data), kind), header,
                                      turned(var), turned(quality), params.uncertainty,
                                      params.format, keep_type=True)
            outputs += written
            warnings += [n for n in notes if n not in warnings]
        return TaskResult(outputs=outputs, steps=self.plan(params), warnings=warnings,
                          data={"images": len(outputs)})


# ------------------------------------------------------------------ blocks


def _factor(axis: int, what: str) -> Any:
    names = {1: " (columns)", 2: " (lines)", 3: " (bands)"}
    return Field(1, ge=1, description=f"{what} along axis {axis}{names.get(axis, '')}.",
                 **({"json_schema_extra": {"positional": True}} if axis <= 2 else {}))


class _BlockParams(TaskParams):
    uncertainty: Literal["VAR", "ERR", "UNCERT"] = uncertainty_field()
    format: Literal["harwood", "iraf"] = format_field()


class _Blocks(Task):
    """What blkavg and blkrep share: a plane at a time, and the world system."""

    package = "imgeom"

    @staticmethod
    def factors(params, ndim: int) -> list[int]:
        """The blocks along numpy's axes, the last being IRAF's first."""
        return [getattr(params, f"b{axis}") for axis in range(ndim, 0, -1)]

    @staticmethod
    def _described(params) -> str:
        given = [getattr(params, f"b{axis}") for axis in range(1, 8)]
        while len(given) > 2 and given[-1] == 1:
            given.pop()
        return " x ".join(map(str, given))

    def blocked(self, data, var, quality, factors, kind, params):
        """The pixels in the type to write, the variance, the DQ and that type."""
        raise NotImplementedError

    def terms(self, factors):
        """The scale and the shift of the pixels, along IRAF's axes."""
        raise NotImplementedError

    def execute(self, params) -> TaskResult:
        import numpy as np

        from ..core import images, imgeom, mef, provenance
        from .imfit import _output, _pairs

        specs, _, names = _pairs([params.input], [params.output])
        outputs, warnings, sizes = [], [], []
        for spec, name in zip(specs, names, strict=True):
            data, header, var, quality = mef.load(spec)
            kind, source = _type(spec), header.copy()
            source.remove("NAXIS", ignore_missing=True)
            source.insert(0, ("NAXIS", data.ndim))
            factors = self.factors(params, data.ndim)
            extra = [axis for axis in range(data.ndim + 1, 8)
                     if getattr(params, f"b{axis}") != 1]
            if extra:
                warnings.append(advice.warn(
                    f"{spec} has {data.ndim} axes: --b{extra[0]} was not used.",
                    "axis 1 is the columns, 2 the lines, 3 the bands of a cube."))
            out, var, quality, kind = self.blocked(
                images.as_type(data, kind), var, quality, factors, kind, params)
            scale, shift = self.terms(factors[::-1])
            imgeom.rescale(source, header, np.float32(scale), np.float32(shift))
            for key in ("BSCALE", "BZERO"):
                header.remove(key, ignore_missing=True)
            provenance.stamp_header(header, [f"{self.name}: {spec}, blocks of "
                                             + self._described(params)])
            target, _ = _output(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            written, notes = mef.save(target, images.as_type(out, kind), header, var, quality,
                                      params.uncertainty, params.format, keep_type=True)
            outputs += written
            sizes.append(" x ".join(map(str, out.shape[::-1])))
            warnings += [n for n in notes if n not in warnings]
        steps = self.plan(params)
        steps[0].measured = {"size": ", ".join(dict.fromkeys(sizes))}
        return TaskResult(outputs=outputs, steps=steps, warnings=warnings,
                          data={"images": len(outputs)})


class BlkavgParams(_BlockParams):
    input: str = Field(..., description="The images. Lists, globs and sections expand.")
    output: str = Field(..., description="One image for each input; the input's own name "
                                         "writes over it.")
    b1: int = _factor(1, "Pixels in a block")
    b2: int = _factor(2, "Pixels in a block")
    b3: int = _factor(3, "Pixels in a block")
    b4: int = _factor(4, "Pixels in a block")
    b5: int = _factor(5, "Pixels in a block")
    b6: int = _factor(6, "Pixels in a block")
    b7: int = _factor(7, "Pixels in a block")
    option: Literal["average", "sum"] = Field("average", description="The mean of each block, "
                                                                     "or its sum.")
    pixtype: WRITTEN = Field(
        AUTO, description="The output's pixel type. auto keeps real and double; the mean of "
                          "integers is written as real and their sum as int. Empty is IRAF's "
                          "way: the input's type, the mean cut to a whole number.")


@register
class Blkavg(_Blocks, Task[BlkavgParams]):
    """IRAF's blkavg, from images/imgeom/src/blkav.gx: the pixels and the world system are
    IRAF 2.18's for real images, and for integers with --pixtype ''."""

    name = "blkavg"
    description = "Average or sum blocks of pixels: software binning."
    Params = BlkavgParams

    def plan(self, params: BlkavgParams) -> list[Step]:
        return [Step(params.option, f"{params.input}, blocks of {self._described(params)}",
                     why=WHY[params.option]),
                Step("write", params.output, why=WHY["scaled wcs"])]

    def terms(self, factors):
        return ([1.0 / b for b in factors], [0.5 - 1.0 / b / 2.0 for b in factors])

    def blocked(self, data, var, quality, factors, kind, params):
        import numpy as np

        from ..core import imgeom

        factors[:] = [min(b, n) for b, n in zip(factors, data.shape, strict=True)]
        many = imgeom.counts(data.shape, factors)
        if data.dtype.kind in "iu" and params.pixtype:
            out = imgeom.blocks(data.astype(np.int64), factors)
            biggest = np.abs(out).max()
            if params.option == "average":
                out = out / many
            elif params.pixtype != AUTO:
                biggest = 0             # the type was asked for
            to = _kind(params.pixtype, kind, "real" if params.option == "average" else
                       "int" if biggest < 2 ** 31 else "double")
        else:
            out = imgeom.blkavg(data, factors, params.option)
            to = _kind(params.pixtype, kind)
            limits = np.iinfo(data.dtype) if data.dtype.kind in "iu" else None
            if limits is not None and (out.max() > limits.max or out.min() < limits.min):
                advice.fail(f"the sums do not fit in the input's type, {kind}",
                            "leave --pixtype out, or give int or double")
        if var is not None:
            var = imgeom.blocks(var, factors)
            if params.option == "average":
                var = var / many ** 2
        if quality is not None:
            quality = imgeom.blocks(quality, factors, np.bitwise_or)
        return out, var, quality, to


class BlkrepParams(_BlockParams):
    input: str = Field(..., description="The images. Lists, globs and sections expand.")
    output: str = Field(..., description="One image for each input; the input's own name "
                                         "writes over it.")
    b1: int = _factor(1, "Times each pixel is repeated")
    b2: int = _factor(2, "Times each pixel is repeated")
    b3: int = _factor(3, "Times each pixel is repeated")
    b4: int = _factor(4, "Times each pixel is repeated")
    b5: int = _factor(5, "Times each pixel is repeated")
    b6: int = _factor(6, "Times each pixel is repeated")
    b7: int = _factor(7, "Times each pixel is repeated")


@register
class Blkrep(_Blocks, Task[BlkrepParams]):
    """IRAF's blkrep, from images/imgeom/src/blkrp.gx: pixels and world system as IRAF
    2.18's."""

    name = "blkrep"
    description = "Repeat each pixel into a block, enlarging without interpolation."
    Params = BlkrepParams

    def plan(self, params: BlkrepParams) -> list[Step]:
        return [Step("repeat", f"{params.input}, blocks of {self._described(params)}",
                     why=WHY["repeat"]),
                Step("write", params.output, why=WHY["scaled wcs"])]

    def terms(self, factors):
        return [float(b) for b in factors], [0.5 - b / 2.0 for b in factors]

    def blocked(self, data, var, quality, factors, kind, params):
        from ..core import imgeom

        return (*(None if plane is None else imgeom.blkrep(plane, factors)
                  for plane in (data, var, quality)), kind)


# --------------------------------------------------------------- resampled


def _save(name, out, header, kind, line, params, var=None, quality=None):
    """A resampled image, or one whose pixels only moved, and what mef has to say."""
    from ..core import images, mef, provenance
    from .imfit import _output

    for key in ("BSCALE", "BZERO"):
        header.remove(key, ignore_missing=True)
    provenance.stamp_header(header, [line])
    target, _ = _output(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    return mef.save(target, images.as_type(out, kind), header, var, quality,
                    params.uncertainty, params.format, keep_type=True)


class MagnifyParams(_BlockParams):
    input: str = Field(..., description="The images, of one or two axes. Lists, globs and "
                                        "sections expand.")
    output: str = Field(..., description="One image for each input; the input's own name "
                                         "writes over it.")
    xmag: float | None = Field(None, description="Magnification in x: 2 doubles the size, 0.5 "
                                                 "halves it, and -3 is one pixel for each 3.",
                               json_schema_extra={"positional": True})
    ymag: float | None = Field(None, description="Magnification in y. Left out: xmag.",
                               json_schema_extra={"positional": True})
    x1: float | None = Field(None, description="Where the output begins, in the input's "
                                               "pixels. Left out: 1.")
    x2: float | None = Field(None, description="Where it ends. Left out: the last column.")
    dx: float | None = Field(None, gt=0, description="Input pixels from one output pixel to "
                                                     "the next, instead of xmag.")
    y1: float | None = Field(None, description="Where the output begins in y.")
    y2: float | None = Field(None, description="Where it ends in y.")
    dy: float | None = Field(None, gt=0, description="The step in y, instead of ymag.")
    interpolation: str = Field("linear", description=INTERPOLANT)
    boundary: Literal["nearest", "constant", "reflect", "wrap"] = Field(
        "nearest", description="How the image is extended past its edges.")
    constant: float = Field(0.0, description="Value for boundary constant.")
    fluxconserve: bool = Field(True, description="Keep the counts of a star. Without it, the "
                                                 "level of the sky is kept.")
    pixtype: WRITTEN = _written()
    logfile: str = Field("STDOUT", description="Where to say what was done, as IRAF does: "
                                               "STDOUT, a file to add to, or empty.")

    _check = field_validator("interpolation")(_known_interpolant)


@register
class Magnify(Task[MagnifyParams]):
    """IRAF's magnify, from images/imgeom/src/t_magnify.x: pixels and world system as IRAF
    2.18's."""

    name = "magnify"
    package = "imgeom"
    description = "Enlarge or reduce images by interpolation."
    Params = MagnifyParams

    @staticmethod
    def _steps(params):
        from ..core import imgeom

        if params.dx is None and params.xmag is None:
            advice.fail("no magnification given",
                        "give --xmag, as in --xmag 2, or the step with --dx")
        ymag = params.xmag if params.ymag is None else params.ymag
        dx = imgeom.step(params.xmag) if params.dx is None else params.dx
        dy = (params.dy if params.dy is not None else
              imgeom.step(ymag) if ymag is not None else dx)
        if not dx or not dy:
            advice.fail("a magnification of 0 leaves no image",
                        "above 1 enlarges, between 0 and 1 reduces, and -3 is one pixel for "
                        "each 3")
        return float(dx), float(dy)

    def plan(self, params: MagnifyParams) -> list[Step]:
        dx, dy = self._steps(params)
        return [Step("magnify", f"{params.input}, a pixel each {dx:g} x {dy:g}, "
                                f"{params.interpolation}", why=WHY["magnify"]),
                Step("write", params.output, why=WHY["scaled wcs"])]

    def execute(self, params: MagnifyParams) -> TaskResult:
        import numpy as np

        from ..core import imgeom, mef
        from .imfit import _pairs

        f32 = np.float32
        dx, dy = map(f32, self._steps(params))
        specs, given, names = _pairs([params.input], [params.output])
        outputs, warnings, said, sizes = [], [], [], []
        how = dict(interp=params.interpolation, boundary=params.boundary,
                   constant=params.constant, flux=params.fluxconserve)
        for spec, src, name in zip(specs, given, names, strict=True):
            data, header, var, quality = mef.load(spec)
            source = header.copy()
            source.remove("NAXIS", ignore_missing=True)
            source.insert(0, ("NAXIS", data.ndim))
            if data.ndim > 2:
                advice.fail(f"{spec} has {data.ndim} axes: magnify takes one or two",
                            "magnify each plane apart, giving it as a section: "
                            "'cube.fits[*,*,3]'")
            try:
                if data.ndim == 1:
                    out, x1 = imgeom.magnify_line(data, dx, params.x1, params.x2, **how)
                    origin = [x1]
                else:
                    out, *origin = imgeom.magnify(data, dx, dy, params.x1, params.x2,
                                                  params.y1, params.y2, **how)
            except ValueError as error:
                advice.fail(f"{spec}: {error}",
                            "look at --x1, --x2, --y1 and --y2, and at the size of the image")
            mags = [f32(f32(1) / d) for d in (dx, dy)][:data.ndim]
            imgeom.rescale(source, header, mags,
                           [f32(f32(1) - f32(m * lo))
                            for m, lo in zip(mags, origin, strict=True)])
            written, notes = _save(name, out, header, _kind(params.pixtype, _type(spec)),
                                   f"magnify: {spec}, a pixel each {dx:g} x {dy:g}, "
                                   f"{params.interpolation}", params)
            outputs += written
            warnings += [n for n in [*notes, *_left_out(spec, var, quality)]
                         if n not in warnings]
            said += self._log(src, name, params, data.shape, dx, dy)
            sizes.append(" x ".join(map(str, out.shape[::-1])))
        if params.logfile and params.logfile != "STDOUT":
            with open(params.logfile, "a", encoding="utf-8") as log:
                log.write("\n".join(said) + "\n")
        steps = self.plan(params)
        steps[0].measured = {"size": ", ".join(dict.fromkeys(sizes))}
        return TaskResult(outputs=outputs, steps=steps, warnings=warnings,
                          data={"images": len(outputs)},
                          stdout=said if params.logfile == "STDOUT" else None)

    @staticmethod
    def _log(src, dst, params, shape, dx, dy) -> list[str]:
        from ..core.apphot_text import fprintf

        said = ["", dst, f"  Magnify image {src} to image {dst}.",
                f"  Interpolation is {params.interpolation}.",
                f"  Boundary extension is {params.boundary}."]
        if params.boundary == "constant":
            said.append(fprintf("  Boundary pixel constant is %g.", params.constant))
        said.append("  Output coordinates in terms of input coordinates:")
        for axis, lo, hi, n, d in (("x", params.x1, params.x2, shape[-1], dx),
                                   ("y", params.y1, params.y2, shape[0], dy))[:len(shape)]:
            said.append(fprintf(f"    {axis}1 = %10.4g, {axis}2 = %10.4g, d{axis} = %10.6g",
                                1.0 if lo is None else lo, float(n) if hi is None else hi,
                                float(d)))
        return said


class ShiftlinesParams(_BlockParams):
    input: str = Field(..., description="The images. Lists, globs and sections expand.")
    output: str = Field(..., description="One image for each input; the input's own name "
                                         "writes over it.")
    shift: float = Field(..., description="Pixels to shift every line by, to the right when "
                                          "positive.", json_schema_extra={"positional": True})
    interp_type: str = Field("linear", description="For a shift with a fraction: "
                                                   + INTERPOLANT)
    boundary_type: Literal["nearest", "constant", "reflect", "wrap"] = Field(
        "nearest", description="How the lines are extended past their ends.")
    constant: float = Field(0.0, description="Value for boundary_type constant.")
    pixtype: WRITTEN = _written()

    _check = field_validator("interp_type")(_known_interpolant)


@register
class Shiftlines(Task[ShiftlinesParams]):
    """IRAF's shiftlines, from images/imgeom/src/shiftlines.x: pixels and world system as
    IRAF 2.18's."""

    name = "shiftlines"
    package = "imgeom"
    description = "Shift every line of an image by the same amount."
    Params = ShiftlinesParams

    def plan(self, params: ShiftlinesParams) -> list[Step]:
        how = "" if params.shift == int(params.shift) else f", {params.interp_type}"
        return [Step("shift", f"{params.input}, {params.shift:+g} px{how}, boundary "
                              f"{params.boundary_type}", why=WHY["shift lines"]),
                Step("write", params.output, why=WHY["scaled wcs"])]

    def execute(self, params: ShiftlinesParams) -> TaskResult:
        import numpy as np

        from ..core import images, imgeom, mef
        from .imfit import _pairs

        specs, _, names = _pairs([params.input], [params.output])
        whole = imgeom.whole(params.shift)
        outputs, warnings = [], []
        for spec, name in zip(specs, names, strict=True):
            data, header, var, quality = mef.load(spec)
            source = header.copy()
            source.remove("NAXIS", ignore_missing=True)
            source.insert(0, ("NAXIS", data.ndim))
            kind = _type(spec)
            if abs(params.shift) > data.shape[-1]:
                advice.fail(f"{spec} has lines of {data.shape[-1]} pixels: a shift of "
                            f"{params.shift:g} leaves nothing of them",
                            "give a shift no longer than the lines")

            def moved(plane, constant=0.0):
                return None if plane is None else imgeom.shiftlines(
                    plane, params.shift, params.interp_type, params.boundary_type, constant)

            out = moved(images.as_type(data, kind), params.constant)
            if whole:
                var, quality = moved(var), moved(quality)
            else:
                warnings += [n for n in _left_out(spec, var, quality) if n not in warnings]
                var = quality = None
            imgeom.rescale(source, header, None,
                           [np.float32(params.shift)] + [0.0] * (data.ndim - 1))
            written, notes = _save(name, out, header,
                                   kind if whole and params.pixtype == AUTO
                                   else _kind(params.pixtype, kind),
                                   f"shiftlines: {spec}, {params.shift:+g} px, "
                                   f"{params.interp_type}", params, var, quality)
            outputs += written
            warnings += [n for n in notes if n not in warnings]
        return TaskResult(outputs=outputs, steps=self.plan(params), warnings=warnings,
                          data={"images": len(outputs)})


# ------------------------------------------------- geotran with no database


class _TurnParams(TaskParams):
    input: list[str] = Field(..., description="Images to transform.")
    output: str = Field(..., description="Where to write: one name per input, a directory, or "
                                         "a template like '%m%tr%'.")
    xin: float | None = Field(None, description="x of the input pixel that goes to xout, "
                                                "yout. Left out: the centre.")
    yin: float | None = Field(None, description="y of that pixel.")
    xout: float | None = Field(None, description="x where it goes. Left out: the centre.")
    yout: float | None = Field(None, description="y where it goes.")
    ncols: float | None = Field(None, description="Columns of the output. Left out: the "
                                                  "input's; 0: enough for the whole image.")
    nlines: float | None = Field(None, description="Lines of the output, in the same way.")
    interpolant: str = Field("linear", description=INTERPOLANT)
    boundary: Literal["nearest", "constant", "reflect", "wrap"] = Field(
        "nearest", description="How the input is extended past its edges.")
    constant: float = Field(0.0, description="Value for boundary constant.")
    pixtype: WRITTEN = _written()
    nxblock: int = Field(512, ge=1, description="Columns of output done at a time.")
    nyblock: int = Field(512, ge=1, description="Lines of output done at a time.")
    verbose: bool = Field(True, description="Say what is transformed.")

    _check = field_validator("interpolant")(_known_interpolant)


class RotateParams(_TurnParams):
    rotation: float = Field(..., description="Angle in degrees, counterclockwise when "
                                             "positive.",
                            json_schema_extra={"positional": True})


class ImlintranParams(_TurnParams):
    xrotation: float = Field(..., description="Rotation of the x axis in degrees, "
                                              "counterclockwise when positive.",
                             json_schema_extra={"positional": True})
    yrotation: float = Field(..., description="Rotation of the y axis. The same as xrotation "
                                              "for a plain rotation; 180 more turns y over.",
                             json_schema_extra={"positional": True})
    xmag: float = Field(..., gt=0, description="Input pixels per output pixel in x: below 1 "
                                               "enlarges.",
                        json_schema_extra={"positional": True})
    ymag: float = Field(..., gt=0, description="Input pixels per output pixel in y.",
                        json_schema_extra={"positional": True})
    fluxconserve: bool = Field(True, description="Keep the counts of a star when the scale "
                                                 "changes.")


def _geotran(params, xrotation, yrotation, xmag=None, ymag=None, flux=False):
    """geotran's parameters, as rotate.cl and imlintran.cl call it."""
    from .immatch import GeotranParams

    return GeotranParams(
        input=params.input, output=params.output, database="", xrotation=xrotation,
        yrotation=yrotation, xin=params.xin, yin=params.yin, xout=params.xout,
        yout=params.yout, xmin=1.0, xmax=params.ncols, ymin=1.0, ymax=params.nlines,
        xscale=1.0, yscale=1.0, xmag=xmag, ymag=ymag, interpolant=params.interpolant,
        boundary=params.boundary, constant=params.constant, fluxconserve=flux,
        nxblock=params.nxblock, nyblock=params.nyblock, verbose=params.verbose)


class _Turn(Task):
    """geotran without a database, as IRAF's two scripts run it."""

    package = "imgeom"

    def geotran(self, params):
        raise NotImplementedError

    def execute(self, params) -> TaskResult:
        from ..core import images, mef
        from .immatch import Geotran

        class Run(Geotran):
            name = self.name

            @staticmethod
            def written(kind: str, _) -> str:
                return _kind(params.pixtype, kind)

        result = Run().execute(self.geotran(params))
        result.steps = self.plan(params)
        for spec in images.expand(params.input):
            _, _, var, quality = mef.load(spec)
            result.warnings += _left_out(spec, var, quality)
        return result


@register
class Rotate(_Turn, Task[RotateParams]):
    """IRAF's rotate, which is geotran with one angle and no database."""

    name = "rotate"
    description = "Rotate images by any angle."
    Params = RotateParams

    def plan(self, params: RotateParams) -> list[Step]:
        return [Step("rotate", f"{', '.join(params.input)}, {params.rotation:g} degrees, "
                               f"{params.interpolant}", why=WHY["rotate"]),
                Step("write", params.output, why=WHY["scaled wcs"])]

    def geotran(self, params):
        return _geotran(params, params.rotation, params.rotation)


@register
class Imlintran(_Turn, Task[ImlintranParams]):
    """IRAF's imlintran, which is geotran with angles, scales and no database."""

    name = "imlintran"
    description = "Rotate, scale and shift images in one step."
    Params = ImlintranParams

    def plan(self, params: ImlintranParams) -> list[Step]:
        return [Step("transform", f"{', '.join(params.input)}, axes turned "
                                  f"{params.xrotation:g} and {params.yrotation:g} degrees, "
                                  f"{params.xmag:g} x {params.ymag:g} pixels in one, "
                                  f"{params.interpolant}", why=WHY["imlintran"]),
                Step("write", params.output, why=WHY["scaled wcs"])]

    def geotran(self, params):
        return _geotran(params, params.xrotation, params.yrotation, params.xmag, params.ymag,
                        params.fluxconserve)
