"""imred.generic: a dark taken off by exposure time, and flats brought to a level of 1.

flatten is in tasks/irred.py, and background and flat1d, which are fits, in tasks/imfit.py."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult, format_field, uncertainty_field
from .imgeom import PIXTYPE, _type
from .irred import INPUT, _lists, _real, _save, _target

WHY = {
    "scale": "The dark current builds up with time, so the dark is multiplied by the ratio of "
             "the two exposure times. Only the dark current does: take the bias off the dark "
             "and the images first, or it is scaled too.",
    "subtract": "What is left was made by light.",
    "level": "The mean of the sample: pixels known to be bad are left out of it.",
    "given": "The level is the one you gave.",
    "divide": "A flat with a level of 1 divides an image and leaves its counts as they were.",
    "low": "Pixels with almost no signal would divide by almost nothing: they become 1, and "
           "do not count for the level.",
}


# ----------------------------------------------------------------- darksub

class DarksubParams(TaskParams):
    input: str = Field(..., description=INPUT, json_schema_extra={"positional": True})
    output: str = Field(..., description="One image for each input; the input's own name "
                                         "writes over it.",
                        json_schema_extra={"positional": True})
    darkimage: str = Field(..., description="The dark, with its bias off.",
                           json_schema_extra={"positional": True})
    exposure: str = Field("", description="The keyword with the exposure time. Empty: "
                                          "DARKTIME, or EXPTIME where there is none.")
    pixtype: PIXTYPE = Field("real", description="The output's pixel type. Empty is IRAF's "
                                                 "default, the input's: whole counts, for "
                                                 "most raw images.")
    verbose: bool = Field(True, description="Say what is taken off each image.")
    uncertainty: Literal["VAR", "ERR", "UNCERT"] = uncertainty_field()
    format: Literal["harwood", "iraf"] = format_field()


def _seconds(header, keyword: str) -> float | None:
    for key in [keyword] if keyword else ["DARKTIME", "EXPTIME"]:
        try:
            return float(header[key])
        except (KeyError, TypeError, ValueError):
            continue
    return None


def _less(data, dark, pixtype: str):
    """The image less the dark. Into an integer type, to the nearest count: IRAF drops the
    fractions of the dark first, and half a count too little is taken off on average."""
    import numpy as np

    from ..core import images

    out = data - dark
    kind = np.dtype(images.PIXTYPES[pixtype])
    if kind.kind == "f":
        return out
    limits = np.iinfo(kind)
    return np.clip(np.rint(out.astype(np.float64)), limits.min, limits.max)


@register
class Darksub(Task[DarksubParams]):
    """IRAF's darksub, from noao/imred/generic/darksub.cl. Checked against IRAF 2.18."""

    name = "darksub"
    package = "generic"
    description = "Subtract a dark, scaled to each image's exposure time."
    Params = DarksubParams

    def plan(self, params: DarksubParams) -> list[Step]:
        return [Step("scale", f"{params.darkimage} by the ratio of "
                              f"{params.exposure or 'the exposure times'}", why=WHY["scale"]),
                Step("subtract", params.input, why=WHY["subtract"]),
                Step("write", params.output)]

    def execute(self, params: DarksubParams) -> TaskResult:
        import numpy as np

        from ..core import iraffmt

        dark, dark_header, dark_var, dark_quality = _real(params.darkimage)
        time = _seconds(dark_header, params.exposure)
        if time is None:
            advice.fail(f"Exposure time for {params.darkimage} not found.",
                        "name its keyword with --exposure")
        if time <= 0:
            advice.fail(f"Exposure time for {params.darkimage} is zero.",
                        "correct it with hedit, or name another keyword with --exposure")
        ins, given, outs = _lists(params.input, params.output)
        written, warnings, rows, text = [], [], [], []
        for spec, name, output in zip(ins, given, outs, strict=True):
            data, header, var, quality = _real(spec)
            seconds = _seconds(header, params.exposure)
            if not seconds or seconds < 0:
                fix = "correct it with hedit, or name another keyword with --exposure"
                warnings.append(advice.problem(
                    f"Exposure time for {name} not found: the image was left out", fix)
                    if seconds is None else advice.problem(
                    f"Exposure time for {name} is zero: the image was left out", fix))
                continue
            if data.shape[-dark.ndim:] != dark.shape:
                advice.fail(f"{name} and {params.darkimage} have different sizes: "
                            f"{data.shape[::-1]} and {dark.shape[::-1]}",
                            "trim both to the same section")
            if ("ZEROCOR" in header) != ("ZEROCOR" in dark_header):
                done, raw = (name, params.darkimage) if "ZEROCOR" in header \
                    else (params.darkimage, name)
                warnings.append(advice.problem(
                    f"{done} had its bias subtracted and {raw} did not",
                    "subtract it from both, with ccdproc, before the dark"))
            ratio = seconds / time
            scaled = dark * np.float32(ratio)
            if var is not None:
                var = None if dark_var is None else var + dark_var * np.float32(ratio) ** 2
            pixtype = params.pixtype or _type(spec)
            files, notes = _save(
                _target(output), _less(data, scaled, pixtype), header, var,
                quality | dark_quality, params,
                f"darksub: {spec} - {ratio:.12g} * {params.darkimage}", pixtype)
            written += files
            warnings += [n for n in notes if n not in warnings]
            rows.append({"image": name, "exposure": seconds, "scale": ratio})
            text += [iraffmt.cnvtime(),
                     f"  {output} = {name} - {ratio:.12g} * {params.darkimage}"]
        data = {"text": text, "values": rows} if params.verbose else {"rows": rows}
        return TaskResult(outputs=written, steps=self.plan(params), data=data,
                          warnings=warnings, history=[f"darksub: {len(rows)} image(s)"])


# ------------------------------------------------------ normalize, normflat

def _level(name, data, quality, section: str, lower, upper) -> float:
    """imstatistics' mean of a sample, as it prints it, which is how the scripts read it."""
    import math

    import numpy as np

    from ..core import dq, iraffmt, pixels
    from .imutil import imstat

    good = (np.asarray(quality) & (0xFFFF & ~(dq.NON_LINEAR | dq.OVERLAP))) == 0
    sample = np.where(good, data, np.nan)
    if section.strip().strip("[]"):
        try:
            sample = sample[pixels.parse_section(section.strip().strip("[]"), data.shape)]
        except (ValueError, IndexError):
            advice.fail(f"cannot read the section '{section}' of {name}",
                        "write it as '[100:900,100:900]', inside the image")
    mean = imstat(sample, ("mean",), lower=lower, upper=upper)["mean"]
    if not math.isfinite(mean):
        advice.fail(f"no pixel of {name} is in the sample",
                    "give a wider --sample-section, or other limits")
    return float(iraffmt.g(mean))


class _LevelFields(TaskParams):
    norm: float | None = Field(None, description="The level to divide by. Left out, the mean "
                                                 "of the sample.")
    sample_section: str = Field("", description="Where to measure the level, as "
                                                "'[100:900,100:900]'; '[*:5,*:5]' is one "
                                                "pixel in five. Empty: the whole image.")
    logfile: str = Field("", description="Append IRAF's log of the run to this file.")
    uncertainty: Literal["VAR", "ERR", "UNCERT"] = uncertainty_field()
    format: Literal["harwood", "iraf"] = format_field()


def _log(params, lines: list[str]) -> None:
    if params.logfile:
        with open(params.logfile, "a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")


def _level_of_one(header) -> None:
    """The level ccdproc multiplies by. Its date would be that of the image before."""
    header["CCDMEAN"] = (1.0, "the flat's level")
    header.remove("CCDMEANT", ignore_missing=True)


class NormalizeParams(_LevelFields):
    images: str = Field(..., description="Images to normalize. Lists, globs and sections "
                                         "expand.", json_schema_extra={"positional": True})
    output: str = Field(
        "", description="Where to write: a name for one image, a,b,c or @list one per "
                        "image, %old%new%, a directory (ending in /) or a prefix. Left "
                        "out, this run's own directory. IRAF writes over the images; name "
                        "them to do the same.")
    lower: float | None = Field(None, description="Pixels below this do not count for the "
                                                  "mean.")
    upper: float | None = Field(None, description="Nor pixels above this.")


@register
class Normalize(Task[NormalizeParams]):
    """IRAF's normalize, from noao/imred/generic/normalize.cl. Checked pixel for pixel
    against IRAF 2.18."""

    name = "normalize"
    package = "generic"
    description = "Divide images by their mean."
    Params = NormalizeParams

    def plan(self, params: NormalizeParams) -> list[Step]:
        return [Step("level", f"the mean of {params.sample_section or 'the whole image'}"
                     if params.norm is None else f"{params.norm:g}",
                     why=WHY["level" if params.norm is None else "given"]),
                Step("divide", f"{params.images} by it", why=WHY["divide"]),
                Step("write", params.output or "this run's directory")]

    def execute(self, params: NormalizeParams) -> TaskResult:
        import numpy as np

        from ..core import images, iraffmt, output
        from .crutil import _destination, _named

        specs = images.expand(params.images)
        if not specs:
            advice.fail(f"'{params.images}' matches no image", "check the name",
                        FileNotFoundError)
        named = _named(params.output, specs)
        written, warnings, rows = [], [], []
        log = [iraffmt.cnvtime(), "  NORMALIZE: Normalize images."]
        for spec in specs:
            data, header, var, quality = _real(spec)
            level = params.norm if params.norm is not None else _level(
                spec, data, quality, params.sample_section, params.lower, params.upper)
            log += [iraffmt.cnvtime(), "  Normalization  for "
                                       f"{images.strip_suffix(str(spec))} = {level:.7g}"]
            if level == 0:
                warnings.append(advice.problem(f"Cannot normalize {spec}: its level is 0",
                                               "give another --sample-section, or --norm"))
                continue
            by = np.float32(level)
            _level_of_one(header)
            target = named.get(str(spec.path)) or _destination(
                params.output, images.strip_suffix(Path(spec.path).name), ".fits", spec,
                output)
            files, notes = _save(_target(str(target)), data / by, header,
                                 None if var is None else var / by ** 2, quality, params,
                                 f"normalize: {spec} / {level:.7g}")
            written += files
            warnings += [n for n in notes if n not in warnings]
            rows.append({"image": str(spec), "level": level})
        _log(params, [*log, iraffmt.cnvtime(), "  NORMALIZE: Done."])
        return TaskResult(outputs=written, steps=self.plan(params), data={"rows": rows},
                          warnings=warnings, history=[f"normalize: {len(rows)} image(s)"])


class NormflatParams(_LevelFields):
    image: str = Field(..., description="The lamp or sky exposure, reduced up to here.",
                       json_schema_extra={"positional": True})
    flatfield: str = Field(..., description="The flat field to write.",
                           json_schema_extra={"positional": True})
    minflat: float | None = Field(None, description="Pixels at this or below become 1, and do "
                                                    "not count for the mean.")


def _above(minflat: float) -> float:
    """The lowest pixel that counts for the mean: above minflat, as the manual says. IRAF
    counts those equal to it too, and then replaces them."""
    import numpy as np

    return float(np.nextafter(np.float32(minflat), np.float32(np.inf)))


def _floored(data, low, level, pixtype: str):
    """The flat, 1 at the low pixels. IRAF writes the level over them in the image's own
    type before it divides, so in an integer image they are a little less than 1."""
    import numpy as np

    return np.where(low, np.float32(1), data / np.float32(level))


@register
class Normflat(Task[NormflatParams]):
    """IRAF's normflat, from noao/imred/generic/normflat.cl. Checked against IRAF 2.18."""

    name = "normflat"
    package = "generic"
    description = "Make a flat field: an image over its mean, and 1 where it has no signal."
    Params = NormflatParams

    def plan(self, params: NormflatParams) -> list[Step]:
        steps = [Step("level", f"the mean of {params.sample_section or 'the whole image'}"
                      if params.norm is None else f"{params.norm:g}",
                      why=WHY["level" if params.norm is None else "given"])]
        if params.minflat is not None:
            steps.append(Step("floor", f"{params.minflat:g} or less becomes 1",
                              why=WHY["low"]))
        return [*steps, Step("divide", f"{params.image} by the level", why=WHY["divide"]),
                Step("write", params.flatfield)]

    def execute(self, params: NormflatParams) -> TaskResult:
        import numpy as np

        from ..core import images, iraffmt

        data, header, var, quality = _real(params.image)
        spec = images.parse(params.image)
        low = np.zeros(data.shape, bool) if params.minflat is None \
            else data <= np.float32(params.minflat)
        level = params.norm if params.norm is not None else _level(
            params.image, data, quality, params.sample_section,
            None if params.minflat is None else _above(params.minflat), None)
        if level == 0:
            advice.fail("Cannot normalize calibration image: its level is 0",
                        "give another --sample-section, or --norm")
        if var is not None:
            var = np.where(low, 0, var / np.float32(level) ** 2)
        _level_of_one(header)
        files, warnings = _save(
            _target(params.flatfield, "flatfield"),
            _floored(data, low, level, _type(spec)), header, var, quality, params,
            f"normflat: {params.image} / {level:.7g}")
        log = [iraffmt.cnvtime(), "  NORMFLAT: Create a flat field.", "",
               f"  Calibration image: {params.image}", f"  Flat field: {params.flatfield}"]
        if params.minflat is not None:
            log.append(f"  Minimum data value used in flat field = {params.minflat:g}")
        _log(params, [*log, f"  Normalization = {level:.7g}", iraffmt.cnvtime(),
                      "  NORMFLAT: Done."])
        return TaskResult(outputs=files, steps=self.plan(params), warnings=warnings,
                          data={"level": level, "set to 1": int(low.sum())},
                          history=[f"normflat: {params.image} / {level:.7g}"])
