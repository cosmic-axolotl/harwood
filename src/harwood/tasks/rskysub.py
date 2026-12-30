"""IRAF's proto.rskysub: the sky of each exposure of a series, from those before and after it.

From iraf-community 2.18, pkg/proto/masks (core/rskysub.py names the files). See
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult, Template, format_field
from .imfilter import _pairs

WHY = {
    "scale": "The sky changes from one exposure to the next. Each is multiplied by one over "
             "its median, and they all stand at the same level before they are combined.",
    "window": "The sky of an exposure comes from its neighbours in time and never from "
              "itself: the stars are at other pixels in them, and the exposure would be taken "
              "from itself.",
    "subtract": "The combined sky is brought to the level of the exposure by the median of "
                "the exposure over it, and taken away.",
    "omasks": "What the clipping threw out, stars above all, is masked too, and then does not "
              "enter the sky of the neighbours.",
}


class RskysubParams(TaskParams):
    input: list[str] = Field(..., description="The exposures, in the order they were taken.",
                             json_schema_extra={"positional": True})
    output: str = Field(..., description="One output for each, a directory or a template. "
                                        "Empty: only the scale factors are found.",
                        json_schema_extra={"positional": True})
    imasks: str = Field("", description="Masks of the input, 0 where it is good: one for all "
                                        "or one for each, !KEYWORD, and ^ before them if 0 is "
                                        "bad.")
    omasks: str = Field("", description="Masks to write: the input's, and what the clipping "
                                        "threw out.")
    hmasks: str = Field("", description="Masks to write where there was no sky: 0 there, 1 "
                                        "elsewhere.")
    rescale: bool = Field(True, description="Find the scale factors again if they are in the "
                                            "headers.")
    scale: str = Field("median", description="median, none, !KEYWORD, a number for all or "
                                             "@file with one for each.")
    useimasks: bool = Field(False, description="Use the masks for the scale factors too.")
    statsec: str = Field("", description="Section the median is taken in, as [100:900,*].")
    lower: float | None = Field(None, description="The median leaves out pixels below this.")
    upper: float | None = Field(None, description="The median leaves out pixels above this.")
    maxiter: int = Field(20, ge=0, description="Passes of the clipping, at most.")
    lnsigrej: float | None = Field(3.0, ge=0, description="Clip at this many sigma below.")
    unsigrej: float | None = Field(3.0, ge=0, description="Clip at this many sigma above.")
    binwidth: float = Field(0.1, gt=0, description="Bins of the median's histogram, in sigma.")
    skyscale: str = Field("SKYSCALE", description="Keyword for the scale factor.")
    resubtract: bool = Field(True, description="Do again the outputs that exist.")
    combine: Literal["average", "median"] = Field("average", description="How the exposures "
                                                                         "are combined.")
    ncombine: int = Field(6, ge=2, description="How many exposures a sky is of.")
    nmin: int = Field(3, ge=2, description="How many at least, near the ends of the series.")
    nlorej: int = Field(0, ge=0, description="average: leave out this many lowest pixels.")
    nhirej: int = Field(0, ge=0, description="average: leave out this many highest pixels.")
    blank: float = Field(0.0, description="Value of the output where there was no sky.")
    skysub: str = Field("SKYSUB", description="Keyword that says the sky was subtracted.")
    holes: str = Field("HOLES", description="Keyword for the name of the output's hmasks.")
    verbose: bool = Field(True, description="Tell what is done.")
    format: Template = format_field()


@dataclass
class _Frame:
    data: Any
    good: Any
    scale: Any
    header: Any
    var: Any
    quality: Any


@register
class Rskysub(Task[RskysubParams]):
    """IRAF's rskysub."""

    name = "rskysub"
    package = "proto"
    description = "Subtract from each exposure the sky of those around it."
    Params = RskysubParams

    def plan(self, params: RskysubParams) -> list[Step]:
        steps = [Step("scale", f"{params.scale}, to {params.skyscale} in the input's headers",
                      why=WHY["scale"])]
        if params.omasks.strip():
            steps.append(Step("mask", params.omasks, why=WHY["omasks"]))
        if params.output.strip():
            what = params.combine
            if what == "average" and (params.nlorej or params.nhirej):
                what += f" without the {params.nlorej} lowest and {params.nhirej} highest"
            steps += [Step("combine", f"{what} of {params.ncombine} around each, at least "
                                      f"{params.nmin}", why=WHY["window"]),
                      Step("subtract", params.output, why=WHY["subtract"])]
        return steps

    # ------------------------------------------------------------ what was asked

    def _names(self, text: str, count: int, what: str) -> list[str]:
        from ..core import images

        names = images.split_list(text) if text.strip() else []
        if names and len(names) != count:
            advice.fail(f"The {what} and image lists don't match",
                        f"give one for each of the {count} images")
        return [n if n.endswith((".pl", ".fits", ".fit")) else f"{n}.pl" for n in names]

    def _masks(self, params, count: int) -> list[tuple[str, bool]]:
        from ..core import images

        text = params.imasks.strip()
        inverse = text.startswith("^")
        names = images.split_list(text[1:] if inverse else text) if text else []
        if len(names) > 1 and len(names) != count:
            advice.fail("The input mask and image lists don't match",
                        "give no mask, one for all, or one for each image")
        return [(name, inverse) for name in (names * count if len(names) == 1 else names)]

    def _factors(self, params, count: int) -> list[float] | None:
        """The scale factors that were given as numbers, and None if they are to be found."""
        text = params.scale.strip()
        if text in ("median", "none") or text.startswith("!"):
            return [1.0] * count if text == "none" else None
        if text.startswith("@"):
            if not Path(text[1:]).is_file():
                advice.fail(f"{text[1:]} not found", "give a file with one factor on each "
                             "line",
                            FileNotFoundError)
            words = Path(text[1:]).read_text(encoding="utf-8").split()
        else:
            words = text.split(",")
        try:
            values = [float(w) for w in words]
        except ValueError:
            advice.fail(f"'{text}' is not a scale",
                        "give median, none, !KEYWORD, a number, or @file with numbers")
        if len(values) == 1:
            values *= count
        if len(values) != count:
            advice.fail("The scaling factor and image lists don't match",
                        f"give one factor, or one for each of the {count} images")
        return values

    def _good(self, name: str, inverse: bool, spec, header, shape):
        from .proto import _through

        if name.startswith("!"):
            key = name[1:]
            inverse ^= key.startswith("^")
            key = key.lstrip("^")
            if key not in header:
                advice.fail(f"{spec} has no keyword {key} to name its mask",
                            "give the masks by name, or write the keyword with harwood hedit")
            name = str(header[key]).strip()
        if name == "EMPTY":
            return None
        return _through(name, inverse, spec, header, shape) != 0

    # ------------------------------------------------------------------- the work

    def execute(self, params: RskysubParams) -> TaskResult:
        import numpy as np

        from ..core import images, iraffmt, mef, pixels, provenance, rskysub

        f32 = np.float32
        warnings: list = []
        specs = images.expand(params.input)
        for spec in specs:
            if not spec.path.exists():
                advice.fail(f"{spec} not found", "check the name of the image",
                            FileNotFoundError)
        count = len(specs)
        if count == 0:
            advice.fail("The input image list is empty", "check the names of the images")
        pairs = _pairs(params.input, params.output, "%.fits%.sub.fits%") \
            if params.output.strip() else []
        for _, target in pairs:
            if Path(target).resolve() in {s.path.resolve() for s in specs}:
                advice.fail(f"{target} is one of the input",
                            "give the output other names: the sky of the next exposures needs "
                            "the input as it was")
        masks = self._masks(params, count)
        omasks = self._names(params.omasks, count, "output mask")
        hmasks = self._names(params.hmasks, count, "holes mask")
        factors = self._factors(params, count)
        found = params.scale.strip() == "median"
        if omasks and not found:
            warnings.append(advice.warn("--omasks were not written",
                                        "they come from the clipping of --scale median"))
            omasks = []
        nmin = params.nmin
        if nmin > params.ncombine:
            nmin = params.ncombine
            warnings.append(advice.warn(f"resetting nmin to {nmin}",
                                        "it cannot be more than --ncombine"))
        if params.combine == "average" and nmin - params.nlorej - params.nhirej < 1:
            advice.fail("Too many rejected pixels",
                        f"with --nmin {nmin}, --nlorej and --nhirej can add up to {nmin - 1}")
        if pairs and count < nmin + 1:
            advice.fail("There are too few images for sky subtraction",
                        f"each needs {nmin} others: give {nmin + 1} images, or a smaller "
                         "--nmin")
        clip = (params.maxiter, params.lnsigrej, params.unsigrej, params.binwidth)
        g = iraffmt.g
        lines: list[str] = []
        scales: list = []
        kept: dict[int, Any] = {}                  # the masks that omasks makes

        def load(k: int) -> _Frame:
            data, header, var, quality = mef.load(specs[k])
            good = self._good(*masks[k], specs[k], header, data.shape) if masks else None
            if masks and good is None:
                good = np.ones(data.shape, bool)
            return _Frame(data.astype(f32), good, None, header, var, quality)

        # The scale factors. Each image is read here, and again when its turn comes.
        written: list[Path] = []
        shape = None
        for k, spec in enumerate(specs):
            header = images.read_header(spec)
            use = bool(masks) and params.useimasks
            named = masks[k][0] if use else "EMPTY"
            lines.append(f"Computing scale factor for image {spec}"
                         + (f" using mask {'^' if use and masks[k][1] else ''}{named}"
                            if found and (use or omasks) else ""))
            present = header.get(params.skyscale)
            if not params.rescale and isinstance(present, int | float) and not omasks:
                scales.append(f32(present))
                lines.append(f"    Using precomputed value {g(float(present))}")
                continue
            if factors is not None:
                factor = factors[k]
            elif not found:
                key = params.scale.strip()[1:].strip()
                factor = header.get(key)
                if not isinstance(factor, int | float):
                    advice.fail(f"{spec} has no number in {key}",
                                "check the keyword, or use --scale median")
            else:
                frame = load(k)
                if shape is not None and frame.data.shape != shape:
                    advice.fail(f"{spec} is not the size of {specs[0]}",
                                "give exposures of one size")
                shape = frame.data.shape
                good = frame.good if use else None
                part = pixels.parse_section(params.statsec, shape) if params.statsec.strip() \
                    else ...
                values = frame.data[part]
                level, (low, high) = rskysub.median(
                    values if good is None else values[good[part]], params.lower, params.upper,
                    *clip)
                if level is None or level <= 0:
                    advice.fail(f"the median of {spec} is "
                                f"{'not defined' if level is None else g(level)}",
                                "the scale is one over it: see that the sky was not "
                                "subtracted before, that --lower and --upper leave pixels, or "
                                "give --scale none")
                factor = float(f32(1) / f32(level))
                if omasks:
                    lo = f32(-3.4028235e38 if low is None else low)
                    hi = f32(3.4028235e38 if high is None else high)
                    ok = (frame.data >= lo) & (frame.data <= hi)
                    kept[k] = ok if good is None else ok & good
            if factor == 0:
                advice.fail(f"the scale factor of {spec} is 0", "give one that is not")
            lines.append(f"    New scale factor is  1 / {g(float(f32(1) / factor))}")
            # Seven digits, as the header has it, and --no-rescale reads it.
            factor = f32(f"{factor:.7g}")
            scales.append(factor)
            if omasks:
                lines.append(f"    Writing new image mask {omasks[k]}")
                written.append(self._write_mask(omasks[k], ~kept[k], header,
                                                f"mask of {spec}"))
            self._keyword(spec, params.skyscale, float(f"{factor:.7g}"), warnings)

        rows = [{"image": str(s), "scale": float(f), "sky": float(f32(1) / f)}
                for s, f in zip(specs, scales, strict=True)]
        if not pairs:
            return TaskResult(data={"rows": rows}, stdout=lines if params.verbose else None,
                              outputs=written, warnings=warnings, steps=self.plan(params))

        held: dict[int, _Frame] = {}

        def frame(number: int) -> _Frame:
            if number not in held:
                got = load(number - 1)
                if shape is not None and got.data.shape != shape:
                    advice.fail(f"{specs[number - 1]} is not the size of the others",
                                "give exposures of one size")
                got.scale = scales[number - 1]
                if omasks:
                    got.good = kept[number - 1]
                held[number] = got
            return held[number]

        middle = params.combine == "median"
        reject = params.ncombine > 2 if middle else params.nlorej + params.nhirej > 0
        running = rskysub.Running()
        for number, (spec, target) in enumerate(pairs, start=1):
            target = Path(target)
            if not params.resubtract and target.exists() \
                    and params.skysub in images.read_header(images.parse(str(target))):
                lines.append(f"The sky subtracted image {target} already exists")
                continue
            start, finish = rskysub.window(number, count, params.ncombine, nmin)
            image = frame(number)
            shape = shape or image.data.shape
            named = "" if image.good is None else " using mask " + (
                omasks[number - 1] if omasks else
                f"{'^' if masks[number - 1][1] else ''}{masks[number - 1][0]}")
            lines.append(f"Sky subtracting image {spec}{named} and writing to {target}")
            others = [k for k in range(start, finish + 1) if k != number]
            if reject:
                sky, many = rskysub.rejected([frame(k) for k in others], params.nlorej,
                                             params.nhirej, middle)
                defined = None if many is None else many > 0
                flat = rskysub.ratio(image.data, sky, defined)
            else:
                running.move(start, finish, frame)
                own = image.scale * image.data
                if image.good is None:
                    share = f32(1) / f32(len(others))
                    sky, defined = share * (running.total - own), None
                else:
                    sky = np.where(image.good, running.total - own, running.total)
                    many = running.count - image.good
                    defined = many > 0
                    sky = np.divide(sky, many.astype(f32), out=np.zeros_like(sky),
                                    where=defined)
                flat = rskysub.ratio(image.data, sky, defined)
            level, _ = rskysub.median(flat if image.good is None else flat[image.good], None,
                                      None, *clip)
            if level is None:
                advice.fail(f"{spec} has no good pixels to set the level of its sky",
                            "look at its mask: 0 is good, and ^ before the name turns it over")
            level = f32(level)
            if reject or image.good is not None:
                out = image.data - level * sky
            else:
                share = level / f32(len(others))
                out = (f32(1) + share * image.scale) * image.data - share * running.total
            hole = None if defined is None or defined.all() else ~defined
            header = image.header.copy()
            header[params.skyscale] = float(f"{image.scale:.7g}")
            header[params.skysub] = f"Sky subtracted with scale factor = {g(float(level))}"
            if hole is not None:
                out[hole] = f32(params.blank)
                if hmasks:
                    written.append(self._write_mask(hmasks[number - 1], defined, header,
                                                    f"holes of {target}"))
                    header[params.holes] = hmasks[number - 1]
                else:
                    warnings.append(advice.warn(
                        f"{int(hole.sum())} pixels of {target} have no sky, and are "
                        f"{params.blank:g}",
                        "they are masked in every exposure around it: --hmasks writes where "
                        "they are"))
            provenance.stamp_header(header, [
                f"rskysub: {params.combine} of {len(others)} exposures, "
                f"{specs[start - 1].path.name} to {specs[finish - 1].path.name}"])
            var = image.var
            if var is not None:
                var = self._variance(var, [frame(k) for k in others], float(level), middle)
            files, notes = mef.save(target, out, header, var, image.quality,
                                    format=params.format)
            written.extend(files)
            warnings.extend(n for n in notes if n not in warnings)
            rows[number - 1].update(output=str(target), level=float(level),
                                    of=[str(specs[k - 1]) for k in others])
            after = rskysub.window(number + 1, count, params.ncombine, nmin)[0] \
                if number < count else 0
            for k in [k for k in held if k < min(after, start)]:
                del held[k]
        return TaskResult(data={"rows": rows}, stdout=lines if params.verbose else None,
                          outputs=written, warnings=warnings, steps=self.plan(params))

    def _variance(self, var, frames, level: float, middle: bool):
        """The image's, and the sky's: that of a mean of the exposures, and pi/2 of it for a
        median. What was rejected counts as if it had not been."""
        import numpy as np

        total, many = np.zeros(var.shape), np.zeros(var.shape)
        for f in frames:
            good = np.ones(var.shape, bool) if f.good is None else f.good
            if f.var is not None:
                total += np.where(good, f.var * float(f.scale) ** 2, 0)
            many += good
        sky = np.divide(total, many ** 2, out=np.zeros(var.shape), where=many > 0)
        return var + level ** 2 * sky * (np.pi / 2 if middle else 1)

    def _write_mask(self, name: str, mask, header, what: str) -> Path:
        import numpy as np
        from astropy.io import fits

        from ..core import images, plio, provenance

        out = images.forget_limits(header.copy())
        if name.endswith((".fits", ".fit")):
            provenance.stamp_header(out, [f"rskysub: {what}"])
            fits.PrimaryHDU(mask.astype(np.int16), out).writeto(name, overwrite=True)
            return Path(name)
        return plio.write(name, mask.astype(np.int64), header=out)

    def _keyword(self, spec, key: str, value: float, warnings: list) -> None:
        """The factor goes to the header of the input, as IRAF's does, for --no-rescale."""
        from astropy.io import fits

        from .protools import _header_at

        index = _header_at(spec)
        try:
            with fits.open(spec.path, mode="update", memmap=False,
                           do_not_scale_image_data=True) as hdul:
                hdul[index].header[key] = (value, "rskysub: 1 / sky level")
        except OSError as error:
            warnings.append(advice.warn(f"{key} was not written in {spec}: {error}",
                                        "the subtraction does not need it; --no-rescale "
                                        "would"))
