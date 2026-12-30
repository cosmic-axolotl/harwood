"""images.imfilter.runmed: the median, pixel by pixel, of the images before and after each one
of a list."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult, Template, format_field
from .crclean import _write_mask
from .imfilter import _pairs, _read

WHY = {
    "scale": "Images with different skies or exposures are brought to one level before they "
             "are compared, or the median would choose the image and not the value.",
    "window": "At each pixel, the values of the images around this one in the list, sorted. "
              "Near the ends of the list the window stops at the first or the last image.",
    "exclude": "The image itself stays out of its own filter. In a difference, this avoids "
               "the zeros of the pixels that are their own median.",
    "clip": "Values too far over the median are stars that moved into this pixel. How far is "
            "counted in distances from the median to the lowest value.",
    "average": "The middle values, as many as asked for: 1 is the median. An even number of "
               "values has two in the middle, and both are averaged.",
    "write": "Always real, with the header of the image it belongs to.",
}


class RunmedParams(TaskParams):
    input: list[str] = Field(
        ..., description="Images, in the order they were taken. Globs, @lists and a,b,c work.",
        json_schema_extra={"positional": True})
    output: Template = Field(
        ..., description="One output per input: names, an @list, a directory or a template "
                         "like '%obj%sky%'.",
        json_schema_extra={"positional": True})
    window: int = Field(..., ge=3, description="Number of images in the running window.",
                        json_schema_extra={"positional": True})
    masks: str = Field("", description="Masks to write, one for each output, with the number "
                                       "of values averaged at each pixel.")
    inmaskkey: str = Field("", description="Keyword of the inputs with the name of a mask: "
                                           "the pixels not 0 in it are left out.")
    outmaskkey: str = Field("HOLES", description="Keyword of the outputs to write the mask's "
                                                 "name in.")
    outtype: Literal["filter", "difference", "ratio"] = Field(
        "filter", description="What to write: the filter, the image less it, or the image "
                              "over it.")
    exclude: bool = Field(False, description="Leave each image out of its own filter.")
    nclip: float = Field(0.0, ge=0, description="Leave out values over median + nclip x "
                                                "(median - lowest). 0 is none.")
    navg: int = Field(1, ge=1, description="Number of middle values to average. 1 is the "
                                           "median.")
    scale: str = Field("none", description="What to multiply each image by: none, mode (1 / "
                                           "its mode), !KEYWORD or @file, a number a line.")
    normscale: bool = Field(True, description="Divide the scales by the first image's.")
    outscale: bool = Field(False, description="Leave the output scaled; off, it goes back to "
                                              "the level of its image.")
    blank: float = Field(0.0, description="The value where every image was left out.")
    storetype: Literal["real", "short"] = Field(
        "real", description="How the images are kept in memory; short rounds them.")
    verbose: bool = Field(True, description="Say what is read and written, as IRAF does.")
    format: Literal["harwood", "iraf"] = format_field()


@register
class Runmed(Task[RunmedParams]):
    """IRAF's runmed, from images/imfilter/src/runmed.x and xtools' rmmed.x (core/runmed.py
    says where IRAF errs). Checked pixel for pixel against IRAF 2.18."""

    name = "runmed"
    package = "imfilter"
    description = "The running median of a list of images, pixel by pixel."
    Params = RunmedParams

    def plan(self, params: RunmedParams) -> list[Step]:
        steps = []
        if params.scale != "none":
            steps.append(Step("scale", params.scale, why=WHY["scale"]))
        steps.append(Step("window", f"{params.window} images", why=WHY["window"]))
        if params.exclude:
            steps.append(Step("exclude", "the image itself", why=WHY["exclude"]))
        if params.nclip:
            steps.append(Step("clip", f"over median + {params.nclip:g} x (median - lowest)",
                              why=WHY["clip"]))
        steps.append(Step("average", f"the middle {params.navg}" if params.navg > 1
                          else "median", why=WHY["average"]))
        steps.append(Step("write", f"{params.outtype}: {params.output}", why=WHY["write"]))
        return steps

    def execute(self, params: RunmedParams) -> TaskResult:
        import numpy as np

        from ..core import images, mef, pixmask, runmed

        f32 = np.float32
        pairs = _pairs(params.input, params.output, "%obj%sky%")
        count, window = len(pairs), params.window
        if window > count:
            advice.fail("Window size exceeds number of images",
                        f"give a window of {count} or less, or more images")
        masks = [str(n) for n in images.outputs_for([s for s, _ in pairs], params.masks)] \
            if params.masks.strip() else []
        scales = self._scale_file(params, count)
        text, written, warnings, rows = [], [], [], []
        kept: dict = {}             # the window: index -> (values, mask, header, scale)
        first = shape = None

        def pack() -> None:
            """The window as it is kept in memory."""
            if params.storetype == "short":
                for k, (values, *rest) in kept.items():
                    kept[k] = (runmed.short(values), *rest)

        def write(index: int, plain: bool) -> None:
            """The output of one image; `plain` is IRAF's way with the last one read."""
            order = sorted(kept)
            stack = np.stack([kept[k][0] for k in order])
            bad = np.stack([kept[k][1] for k in order])
            at = order.index(index)
            level, used = runmed.value(stack, bad, at if params.exclude else None,
                                       params.nclip, params.navg, params.blank,
                                       plain=plain and not params.exclude)
            pack()
            back = f32(1) if params.outscale else f32(1) / kept[index][3]
            if params.outtype == "filter":
                result = back * level
            elif params.outtype == "difference":
                result = back * (stack[at] - level)
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    result = np.where(level != 0, stack[at] / level, f32(params.blank))
            spec, destination = pairs[index]
            header = kept[index][2]
            if params.verbose:
                text.append(f"  Writing {destination} ...")
            if masks:
                if params.verbose:
                    text.append(f"  Writing mask {masks[index]} ...")
                path = _write_mask(masks[index], used, header)
                written.append(path)
                if params.outmaskkey.strip():
                    header[params.outmaskkey.strip()] = str(path)
            header.add_history(f"runmed: {params.outtype}, window of {window} around {spec}")
            files, notes = mef.save(destination, result.astype(f32), header, None, None,
                                    format=params.format, keep_type=True)
            written.extend(files)
            warnings.extend(n for n in notes if n not in warnings)
            rows.append({"image": str(spec), "scale": float(kept[index][3]),
                         "blank": int((used == 0).sum()), "output": str(destination)})

        done = 0
        for index, (spec, _) in enumerate(pairs):
            frame = _read(spec)
            data = frame.real[frame.section] if frame.section else frame.real
            if params.verbose:
                text.append(f"  Reading {spec} ...")
            if shape is None:
                shape = data.shape
            elif data.shape != shape:
                advice.fail(f"Image sizes are not the same: {spec}",
                            "give images of one size, or sections of them")
            mask = np.zeros(shape, bool)
            key = params.inmaskkey.strip()
            if key:
                name = str(frame.header.get(key, "")).strip()
                if name:
                    if params.verbose:
                        text.append(f"  Reading mask {name} ...")
                    mask = pixmask.read(name, frame.header, shape) != 0
                else:
                    warnings.append(advice.note(
                        f"{spec} has no {key} keyword: all its pixels are used",
                        "add it with hedit if the image has a mask"))
            scale = self._scale(params, scales, index, spec, frame, data, mask, text)
            first = scale if first is None else first
            if params.normscale:
                scale = scale / first
            if params.verbose and params.scale != "none":
                from ..core.iraffmt import printf

                text.append(f"    scale = {printf(float(scale))}")
            kept[index] = (scale * data, mask, frame.header, scale)
            kept.pop(index - window, None)
            if index < window - 1:
                pack()
                continue
            write(done, True)
            done += 1
            while done <= window // 2 or count - (window - 1) // 2 <= done < count:
                write(done, False)
                done += 1
        data = {"rows": rows}
        if text:
            data["text"] = text
        return TaskResult(outputs=written, steps=self.plan(params), data=data,
                          warnings=warnings, history=[f"runmed: {count} images"])

    def _scale_file(self, params, count: int) -> list | None:
        from pathlib import Path

        if params.scale in ("none", "mode") or params.scale[:1] == "!":
            return None
        if not params.scale.startswith("@"):
            advice.fail(f"Bad scale specification: {params.scale}",
                        "give none, mode, !KEYWORD or @file")
        path = Path(params.scale[1:])
        if not path.is_file():
            advice.fail(f"there is no file {path}", "write one number a line in it, or give "
                                                    "none, mode or !KEYWORD",
                        FileNotFoundError)
        lines = [ln.split() for ln in path.read_text(encoding="utf-8").splitlines()
                 if ln.strip()]
        try:
            values = [float(ln[0]) for ln in lines]
        except ValueError:
            advice.fail(f"Scale file error: {path} has something that is not a number",
                        "write one number a line, in the order of the images")
        if len(values) != count:
            advice.fail(f"Scale file error: {path} has {len(values)} numbers for {count} "
                        "images", "write one number a line, in the order of the images")
        return values

    def _scale(self, params, scales, index, spec, frame, data, mask, text):
        import numpy as np

        from ..core import runmed
        from ..core.iraffmt import printf

        if scales is not None:
            value = np.float32(scales[index])
        elif params.scale.startswith("!"):
            key = params.scale[1:]
            if key not in frame.header:
                advice.fail(f"{spec} has no {key} keyword", "name one all the images have, or "
                                                            "give the scales in an @file")
            value = np.float32(frame.header[key])
        elif params.scale == "mode":
            values = runmed.sample(data, mask if mask.any() else None)
            mean, _, median, mode = runmed.statistics(values, frame.kind == "short")
            if params.verbose:
                text.append(f"    nsample={len(values)}, mean={printf(mean)}, "
                            f"median={printf(median)}, mode={printf(mode)}")
            value = np.float32(1) / np.float32(mode) if mode != 0 else np.float32(1)
        else:
            value = np.float32(1)
        return value if value != 0 else np.float32(1)
