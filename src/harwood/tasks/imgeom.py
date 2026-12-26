"""imgeom: images put together and turned about, the pixels not resampled.

``imjoin``     images end to end along an axis (images.imutil in IRAF)
``im3dtran``   a cube's axes in another order
``imtranspose``  an image's lines made columns
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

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
}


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
                                "join along one of its axes; to pile images up in a new one, "
                                "imstack is IRAF's task")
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
