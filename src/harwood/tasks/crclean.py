"""imred.crutil: cosmic rays found against the pixels around them, in one image or in
several, and what is done with their masks.

``crmedian``   pixels far from the median around them
``craverage``  pixels far from the average around them, outside objects
``crnebula``   crmedian, but for the fine structure of a nebula
``crgrow``     a mask with its cosmic rays made wider
``crfix``      the pixels of a mask interpolated from their neighbours
``credit``     cosmic rays taken out at the cursor (imedit)
``crcombine``  exposures combined without them (imcombine)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult, format_field, uncertainty_field
from .imcombine import ImCombine, ImCombineParams
from .imedit import Imedit
from .imgeom import _type
from .irred import INPUT, _lists, _save, _target

WHY = {
    "median": "The median of the pixels around says what the pixel would be without the "
              "cosmic ray, as long as the ray covers less than half of them. The core of a "
              "sharp star is far from it too.",
    "average": "The average of the pixels around, without the pixel itself, says what it "
               "would be. In a star the pixels around are bright too, and the average rises "
               "over the background: that is how a star is told from a cosmic ray.",
    "model": "The noise expected at that level: sqrt(var0 + var1*level + var2*level^2), in "
             "counts. For a CCD, var0 is (read noise / gain)^2 and var1 is 1 / gain.",
    "measured": "With no noise model the sigma is measured in squares of the image: half the "
                "distance between the values with 15.87 and 84.13 per cent of the pixels "
                "below them, which a few cosmic rays do not move.",
    "objects": "Where the average is over the background the pixel belongs to an object, and "
               "is not a candidate.",
    "judge": "A pixel too many sigmas from the prediction, up or down, takes the predicted "
             "value and is flagged.",
    "ring": "A ring median leaves out the centre. Where it differs from the box's median "
            "there is structure as thin as a cosmic ray, a filament or a star, and nothing is "
            "touched there.",
    "grow": "The fainter edge of a cosmic ray is under the limits. Each pixel within the "
            "radius of one in the mask joins it.",
    "fix": "Each cosmic ray is crossed along its narrowest side, by a straight line between "
           "the good pixels on either side.",
}


class _Kept(TaskParams):
    uncertainty: Literal["VAR", "ERR", "UNCERT"] = uncertainty_field()
    format: Literal["harwood", "iraf"] = format_field()


class _Noise(_Kept):
    var0: float = Field(0.0, ge=0, description="Noise model, the constant term: (read noise / "
                                               "gain) squared, in counts.")
    var1: float = Field(0.0, ge=0, description="Noise model, the term in the counts: "
                                               "1 / gain.")
    var2: float = Field(0.0, ge=0, description="Noise model, the term in the counts squared: "
                                               "the square of the flat field's error. With "
                                               "the three at 0 the sigma is measured in the "
                                               "image.")


OUTPUT = "One image for each input, without its cosmic rays; '' for none."
CRMASK = ("Masks to write, one for each input: 1 at a cosmic ray, 0 elsewhere. A name ending "
          "in .pl is written as IRAF's pixel list.")


def _model(params) -> bool:
    return bool(params.var0 or params.var1 or params.var2)


def _sigma_step(params, box: str) -> Step:
    if _model(params):
        return Step("sigma", f"{params.var0:g} + {params.var1:g} x level + {params.var2:g} x "
                             "level^2", why=WHY["model"])
    return Step("sigma", f"measured in squares of {box}", why=WHY["measured"])


def _names(params, options) -> tuple[list, list, dict]:
    """The inputs, as given, and the names of each kind of output: none are a list of ''."""
    specs, given, names = [], [], {}
    for option in options:
        text = getattr(params, option)
        found, given, listed = _lists(params.input, text or params.input)
        specs = specs or found
        names[option] = listed if text.strip() else [""] * len(found)
    if not any(any(n) for n in names.values()):
        named = ", ".join(o if o == "output" else f"--{o}" for o in options)
        advice.fail("no output was asked for", f"name one: {named}")
    return specs, given, names


def _frame(spec, label: str):
    from ..core import mef

    data, header, var, quality = mef.load(spec)
    if data.ndim != 2:
        advice.fail(f"{label} has {data.ndim} axes, and cosmic rays are looked for in two",
                    "give a plane of a cube as a section, 'cube.fits[*,*,1]'")
    return data, header, var, quality


def _write_mask(name: str, mask, header) -> Path:
    """A mask as an image of integers, or IRAF's pixel list."""
    import numpy as np
    from astropy.io import fits

    from ..core import plio

    path = Path(name) if name.endswith(".pl") else _target(name, "crmask")
    if path.suffix == ".pl":
        path.parent.mkdir(parents=True, exist_ok=True)
        return plio.write(path, np.asarray(mask, np.int32), header=header)
    header = header.copy()
    for key in ("BSCALE", "BZERO"):
        header.remove(key, ignore_missing=True)
    top = int(np.max(mask, initial=0))
    kind = np.uint8 if top < 256 else np.int16 if top < 32768 else np.int32
    fits.PrimaryHDU(np.asarray(mask, kind), header).writeto(path, overwrite=True)
    return path


def _cleaned(name, data, header, var, quality, low, high, value, params, line, pixtype):
    """The image with `value` where it was hit, the DQ saying why and the variance the
    neighbours'."""
    import numpy as np

    from ..core import dq
    from .crutil import _local_variance

    hit = low | high
    quality = (quality | np.where(high, dq.COSMIC_RAY, 0)
               | np.where(low, dq.BAD_PIXEL, 0)).astype(dq.DTYPE)
    if var is not None:
        var = _local_variance(var, hit)
    return _save(_target(name), np.where(hit, value, data), header.copy(), var, quality,
                 params, line, pixtype)


def _plane(name: str, option: str, data, header, params, line: str):
    """One of the images the detection was made with, in real."""
    from ..core import dq

    return _save(_target(name, option), data, header.copy(), None, dq.empty(data.shape),
                 params, line)


def _too_many(label: str, count: int, size: int, warnings: list) -> None:
    if count > 0.02 * size:
        warnings.append(advice.warn(
            f"{label}: {100 * count / size:.1f} per cent of the pixels were taken for cosmic "
            "rays, too many to be only that.",
            "check --var0 and --var1 against the detector, or raise the sigmas "
            "a pixel must be over."))


class _Outputs:
    """What was written, the notes on it and the counts, image by image."""

    def __init__(self) -> None:
        self.files: list = []
        self.warnings: list = []
        self.rows: list = []

    def add(self, saved) -> None:
        files, notes = saved
        self.files += files
        self.warnings += [n for n in notes if n not in self.warnings]

    def result(self, steps, task: str) -> TaskResult:
        total = sum(row["cosmic rays"] for row in self.rows)
        for step in steps:
            if step.action == "judge":
                step.measured = {"images": len(self.rows), "pixels": total}
        return TaskResult(outputs=self.files, steps=steps, warnings=self.warnings,
                          data={"rows": self.rows}, history=[f"{task}: {total} pixels"])


# ---------------------------------------------------------------- crmedian

class CrmedianParams(_Noise):
    input: str = Field(..., description=INPUT, json_schema_extra={"positional": True})
    output: str = Field(..., description=OUTPUT, json_schema_extra={"positional": True})
    crmask: str = Field("", description=CRMASK)
    median: str = Field("", description="Images of the median to write.")
    sigma: str = Field("", description="Images of the sigma to write.")
    residual: str = Field("", description="Images of (pixel - median) / sigma to write: the "
                                          "limits are values of it.")
    lsigma: float = Field(10.0, description="Sigmas under the median a pixel is bad from.")
    hsigma: float = Field(3.0, description="Sigmas over the median a pixel is a cosmic ray "
                                           "from.")
    ncmed: int = Field(5, ge=1, description="Columns of the median's box.")
    nlmed: int = Field(5, ge=1, description="Lines of the median's box.")
    ncsig: int = Field(25, ge=10, description="Columns of the squares the sigma is measured "
                                              "in.")
    nlsig: int = Field(25, ge=10, description="Lines of them.")


@register
class Crmedian(Task[CrmedianParams]):
    """IRAF's crmedian, from noao/imred/crutil/src/t_crmedian.x. Checked pixel for pixel
    against IRAF 2.18."""

    name = "crmedian"
    package = "crutil"
    description = "Find cosmic rays far from the median around them, and replace them by it."
    Params = CrmedianParams

    def plan(self, params: CrmedianParams) -> list[Step]:
        return [Step("median", f"of {params.ncmed} x {params.nlmed} pixels",
                     why=WHY["median"]),
                _sigma_step(params, f"{params.ncsig} x {params.nlsig}"),
                Step("judge", f"{params.lsigma:g} sigma under, {params.hsigma:g} over",
                     why=WHY["judge"]),
                Step("write", params.output or params.crmask)]

    def execute(self, params: CrmedianParams) -> TaskResult:
        from ..core import crclean

        specs, given, names = _names(params, ("output", "crmask", "median", "sigma",
                                              "residual"))
        out = _Outputs()
        for k, (spec, label) in enumerate(zip(specs, given, strict=True)):
            data, header, var, quality = _frame(spec, label)
            if params.ncmed > data.shape[1] or params.nlmed > data.shape[0]:
                advice.fail(f"{label} is smaller than the median's box",
                            "give a smaller --ncmed and --nlmed")
            median, sigma = crclean.crmedian(data, params.ncmed, params.nlmed, params.ncsig,
                                             params.nlsig, params.var0, params.var1,
                                             params.var2)
            low, high = crclean.outside(data, median, sigma, params.lsigma, params.hsigma)
            count = int((low | high).sum())
            line = f"crmedian: {count} pixels of {label} by the median"
            if names["output"][k]:
                out.add(_cleaned(names["output"][k], data, header, var, quality, low, high,
                                 median, params, line, _type(spec)))
            if names["crmask"][k]:
                out.files.append(_write_mask(names["crmask"][k], low | high, header))
            for option, plane in (("median", median), ("sigma", sigma), ("residual", None)):
                if names[option][k]:
                    plane = crclean.residual(data, median, sigma) if plane is None else plane
                    out.add(_plane(names[option][k], option, plane, header, params,
                                   f"crmedian: the {option} of {label}"))
            _too_many(label, count, data.size, out.warnings)
            out.rows.append({"image": label, "cosmic rays": int(high.sum()),
                             "low pixels": int(low.sum())})
        return out.result(self.plan(params), "crmedian")


# --------------------------------------------------------------- craverage

class CraverageParams(_Noise):
    input: str = Field(..., description=INPUT, json_schema_extra={"positional": True})
    output: str = Field(..., description=OUTPUT, json_schema_extra={"positional": True})
    crmask: str = Field("", description="Masks, one for each input. One that exists is read "
                                        "first, and its pixels are left out of everything and "
                                        "keep their values; what is found is added to it. "
                                        "!KEYWORD is the mask the image names there.")
    average: str = Field("", description="Images of the average minus the background to "
                                         "write.")
    sigma: str = Field("", description="Images of the sigma to write.")
    navg: int = Field(5, ge=3, description="Side of the average's box; an even one is the "
                                           "next odd one.")
    nrej: int = Field(0, ge=0, description="Highest pixels left out of the average. IRAF "
                                           "stops it at half of --navg, rounded down, minus "
                                           "one.")
    nbkg: int = Field(5, ge=1, description="Width of the background around the box.")
    nsig: int = Field(25, ge=10, description="Side of the squares the sigma is measured in.")
    crval: int = Field(1, ge=0, description="Value of a cosmic ray in the mask; 0 leaves it "
                                            "out.")
    lcrsig: float = Field(10.0, description="Sigmas under the average a pixel is bad from.")
    hcrsig: float = Field(5.0, description="Sigmas over the average a pixel is a cosmic ray "
                                           "from.")
    crgrow: float = Field(0.0, ge=0, description="Make the cosmic rays wider in the mask by "
                                                 "this radius; under 1 does nothing.")
    objval: int = Field(0, ge=0, description="Value of an object in the mask; 0 leaves it "
                                             "out.")
    lobjsig: float = Field(10.0, description="Sigmas of the average under the background an "
                                             "object begins at.")
    hobjsig: float = Field(5.0, description="Sigmas of the average over the background an "
                                            "object begins at; a large number looks for "
                                            "cosmic rays in the objects too.")
    objgrow: float = Field(0.0, ge=0, description="Make the objects wider in the mask by this "
                                                  "radius.")


@register
class Craverage(Task[CraverageParams]):
    """IRAF's craverage, from noao/imred/crutil/src/t_craverage.x. Checked pixel for pixel
    against IRAF 2.18."""

    name = "craverage"
    package = "crutil"
    description = "Find cosmic rays far from the average around them, outside objects."
    Params = CraverageParams

    def plan(self, params: CraverageParams) -> list[Step]:
        side = 2 * max(1, params.navg // 2) + 1
        return [Step("average", f"of {side} x {side} pixels, and the median of {params.nbkg} "
                                "around them", why=WHY["average"]),
                _sigma_step(params, f"{params.nsig} x {params.nsig}"),
                Step("objects", f"{params.lobjsig:g} sigma under the background, "
                                f"{params.hobjsig:g} over", why=WHY["objects"]),
                Step("judge", f"{params.lcrsig:g} sigma under, {params.hcrsig:g} over",
                     why=WHY["judge"]),
                Step("write", params.output or params.crmask)]

    def execute(self, params: CraverageParams) -> TaskResult:
        import numpy as np

        from ..core import crclean

        keyword = params.crmask.strip()
        keyword = keyword if keyword.startswith("!") else ""
        given_mask = params.model_copy(update={"crmask": params.input}) if keyword else params
        specs, given, names = _names(given_mask, ("output", "crmask", "average", "sigma"))
        out, objects = _Outputs(), 0
        half, nrej = crclean.half_box(params.navg, params.nrej)
        if nrej < params.nrej:
            out.warnings.append(advice.warn(
                f"--nrej {params.nrej} was taken as {nrej}, the most for a box of "
                f"{2 * half + 1}, as in IRAF",
                "give a larger --navg to leave more pixels out of the average"))
        for k, (spec, label) in enumerate(zip(specs, given, strict=True)):
            data, header, var, quality = _frame(spec, label)
            name, mask = keyword or names["crmask"][k], None
            if name:
                name, mask = _existing(name, header, spec, data.shape)
            average, ground, sigma = crclean.craverage(
                data, mask, params.navg, params.nrej, params.nbkg, params.nsig, params.var0,
                params.var1, params.var2)
            obj, low, high = crclean.judge(
                data, average, ground, sigma, mask, params.navg, params.lcrsig, params.hcrsig,
                params.lobjsig, params.hobjsig)
            count = int((low | high).sum())
            objects += int(obj.sum())
            if names["output"][k]:
                kind = _type(spec)
                out.add(_cleaned(names["output"][k], data, header, var, quality, low, high,
                                 average, params, f"craverage: {count} pixels of {label} by "
                                 "the average around them",
                                 kind if kind == "double" else "real"))
            if name:
                found = np.zeros(data.shape, np.int32) if mask is None else mask.copy()
                found[obj], found[low | high] = params.objval, params.crval
                if params.crval == params.objval:
                    found = crclean.grow(found, max(params.crgrow, params.objgrow),
                                         params.crval, params.crval)
                else:
                    found = crclean.grow(found, params.crgrow, params.crval, params.crval)
                    found = crclean.grow(found, params.objgrow, params.objval, params.objval)
                out.files.append(_write_mask(name, found, header))
            known = (average != crclean.INDEF) & (ground != crclean.INDEF)
            for option, plane in (
                    ("average", np.where(known, average - ground, 0)),
                    ("sigma", np.where(sigma != crclean.INDEF, sigma, 0))):
                if names[option][k]:
                    out.add(_plane(names[option][k], option, plane, header, params,
                                   f"craverage: the {option} of {label}"))
            _too_many(label, count, data.size, out.warnings)
            out.rows.append({"image": label, "cosmic rays": int(high.sum()),
                             "low pixels": int(low.sum()), "in objects": int(obj.sum())})
        steps = self.plan(params)
        steps[2].measured = {"pixels": objects}
        return out.result(steps, "craverage")


def _existing(name: str, header, spec, shape):
    """The name of an image's mask, and the mask when there is one already."""
    from ..core import pixmask

    if name.startswith("!"):
        resolved, _ = pixmask.resolve(name, header)
        if not resolved:
            advice.fail(f"{spec} has no {name[1:]} keyword",
                        "name the masks instead, or add the keyword with hedit")
        name = resolved
    paths = [Path(name)] if Path(name).suffix else [Path(f"{name}.fits"), Path(f"{name}.pl")]
    for path in paths:
        if path.is_file():
            return str(path), pixmask.read(str(path), header, shape)
    return name, None


# ---------------------------------------------------------------- crnebula

class CrnebulaParams(_Noise):
    input: str = Field(..., description=INPUT, json_schema_extra={"positional": True})
    output: str = Field(..., description=OUTPUT, json_schema_extra={"positional": True})
    crmask: str = Field("", description=CRMASK)
    residual: str = Field("", description="Images of (pixel - median) / sigma to write.")
    rmedresid: str = Field("", description="Images of (median - ring median) / sigma to "
                                           "write: far from 0, there is fine structure.")
    var0: float = Field(1.0, ge=0, description="Noise model, the constant term: (read noise / "
                                               "gain) squared, in counts.")
    sigmed: float = Field(3.0, description="Sigmas over the median a pixel is a cosmic ray "
                                           "from.")
    sigrmed: float = Field(3.0, description="Sigmas between the two medians that make it fine "
                                            "structure instead.")
    mbox: int = Field(5, ge=1, description="Side of the median's box.")
    rin: float = Field(1.5, ge=0, description="Inner radius of the ring, a little over a "
                                              "cosmic ray's.")
    rout: float = Field(6.0, gt=0, description="Outer radius of the ring.")


@register
class Crnebula(Task[CrnebulaParams]):
    """IRAF's crnebula.cl, with the crmedian and the rmedian it calls. Checked pixel for pixel
    against IRAF 2.18."""

    name = "crnebula"
    package = "crutil"
    description = "Find cosmic rays in images with fine nebular structure."
    Params = CrnebulaParams

    def plan(self, params: CrnebulaParams) -> list[Step]:
        return [Step("median", f"of {params.mbox} x {params.mbox} pixels", why=WHY["median"]),
                _sigma_step(params, "25 x 25"),
                Step("ring", f"between {params.rin:g} and {params.rout:g} pixels",
                     why=WHY["ring"]),
                Step("judge", f"{params.sigmed:g} sigma over the median, and the two medians "
                              f"within {params.sigrmed:g}", why=WHY["judge"]),
                Step("write", params.output or params.crmask)]

    def execute(self, params: CrnebulaParams) -> TaskResult:
        import numpy as np

        from ..core import crclean

        if params.rin >= params.rout or not crclean.ring(params.rin, params.rout).any():
            advice.fail(f"no pixels between {params.rin:g} and {params.rout:g}",
                        "give a --rin smaller than --rout")
        specs, given, names = _names(params, ("output", "crmask", "residual", "rmedresid"))
        out, spared = _Outputs(), 0
        for k, (spec, label) in enumerate(zip(specs, given, strict=True)):
            data, header, var, quality = _frame(spec, label)
            if params.mbox > min(data.shape):
                advice.fail(f"{label} is smaller than the median's box",
                            "give a smaller --mbox")
            median, _, resid, fine = crclean.nebula(
                data, params.var0, params.var1, params.var2, params.mbox, params.rin,
                params.rout)
            over = resid >= params.sigmed
            thin = np.abs(fine) > params.sigrmed
            high, low = over & ~thin, np.zeros(data.shape, bool)
            count = int(high.sum())
            spared += int((over & thin).sum())
            if names["output"][k]:
                out.add(_cleaned(names["output"][k], data, header, var, quality, low, high,
                                 median, params, f"crnebula: {count} pixels of {label} by the "
                                 "median", _type(spec)))
            if names["crmask"][k]:
                out.files.append(_write_mask(names["crmask"][k], high, header))
            for option, plane in (("residual", resid), ("rmedresid", fine)):
                if names[option][k]:
                    out.add(_plane(names[option][k], option, plane, header, params,
                                   f"crnebula: the {option} of {label}"))
            _too_many(label, count, data.size, out.warnings)
            out.rows.append({"image": label, "cosmic rays": count,
                             "fine structure": int((over & thin).sum())})
        steps = self.plan(params)
        steps[2].measured = {"left alone": spared}
        return out.result(steps, "crnebula")


# ------------------------------------------------------------------ crgrow

class CrgrowParams(TaskParams):
    input: str = Field(..., description="Masks: images or pixel lists (.pl). Lists and globs "
                                        "expand.", json_schema_extra={"positional": True})
    output: str = Field(..., description="One mask for each input; the input's own name "
                                         "writes over it.",
                        json_schema_extra={"positional": True})
    radius: float = Field(1.0, ge=0, description="How far a cosmic ray grows, between the "
                                                 "centres of the pixels: 1 is a plus, 1.5 a "
                                                 "square. Under 1 nothing grows.")
    inval: int | None = Field(None, description="Grow only this value. Empty: all but 0.")
    outval: int | None = Field(None, description="The value of what has grown, and of what it "
                                                 "grew from. Empty: the one it had.")


@register
class Crgrow(Task[CrgrowParams]):
    """IRAF's crgrow, from noao/imred/crutil/src/t_crgrow.x. Checked pixel for pixel against
    IRAF 2.18."""

    name = "crgrow"
    package = "crutil"
    description = "Make the cosmic rays of a mask wider."
    Params = CrgrowParams

    def plan(self, params: CrgrowParams) -> list[Step]:
        what = "every value" if params.inval is None else f"value {params.inval}"
        return [Step("grow", f"{what} by {params.radius:g} pixels", why=WHY["grow"],
                     skipped=params.radius < 1, reason="the radius is under 1"
                     if params.radius < 1 else ""),
                Step("write", params.output)]

    def execute(self, params: CrgrowParams) -> TaskResult:
        import numpy as np

        from ..core import crclean
        from .imedit import _read_mask

        specs, given, names = _lists(params.input, params.output)
        files, rows = [], []
        for spec, label, name in zip(specs, given, names, strict=True):
            mask, header, _ = _read_mask(spec)
            mask = np.asarray(mask, np.int32)
            if mask.ndim > 2:
                advice.fail(f"{label} has {mask.ndim} axes, and a mask here has one or two",
                            "give a plane of it, 'mask.fits[*,*,1]'")
            grown = crclean.grow(mask, params.radius, params.inval, params.outval)
            if name == label and spec.path.suffix == ".pl":
                name = str(spec.path)
            files.append(_write_mask(name, grown, header))
            rows.append({"mask": label, "before": int((mask != 0).sum()),
                         "after": int((grown != 0).sum())})
        steps = self.plan(params)
        steps[0].measured = {"before": sum(r["before"] for r in rows),
                             "after": sum(r["after"] for r in rows)}
        return TaskResult(outputs=files, steps=steps, data={"rows": rows},
                          history=[f"crgrow: {params.radius:g} pixels"])


# ------------------------------------------------------------------- crfix

class CrfixParams(_Kept):
    input: str = Field(..., description=INPUT, json_schema_extra={"positional": True})
    output: str = Field(..., description="One image for each input; the input's own name "
                                         "writes over it.",
                        json_schema_extra={"positional": True})
    crmask: str = Field(..., description="Masks, not 0 at a cosmic ray: one for all the "
                                         "images, or one each. BPM is the one the image names "
                                         "there; DQ, the pixels its own DQ flags.",
                        json_schema_extra={"positional": True})


@register
class Crfix(Task[CrfixParams]):
    """IRAF's crfix.cl: fixpix, on a copy of the image. Checked pixel for pixel against
    IRAF 2.18."""

    name = "crfix"
    package = "crutil"
    description = "Replace the cosmic rays of a mask by interpolation."
    Params = CrfixParams

    def plan(self, params: CrfixParams) -> list[Step]:
        return [Step("fix", f"{params.input}, where {params.crmask} is not 0", why=WHY["fix"]),
                Step("write", params.output)]

    def execute(self, params: CrfixParams) -> TaskResult:
        from .proto import Fixpix, FixpixParams

        _, given, names = _lists(params.input, params.output)
        masks = [m.strip() for m in params.crmask.split(",") if m.strip()]
        done = Fixpix().execute(FixpixParams(
            images=given, masks=masks, output=",".join(str(_target(n)) for n in names),
            uncertainty=params.uncertainty, format=params.format))
        steps = self.plan(params)
        steps[0].measured = done.steps[1].measured
        return TaskResult(outputs=done.outputs, steps=steps, data=done.data,
                          warnings=done.warnings,
                          history=[h.replace("fixpix", "crfix") for h in done.history])


# ------------------------------------------------------ credit, crcombine

@register
class Credit(Imedit):
    """IRAF's credit.cl: imedit under the name of what it is used for here."""

    name = "credit"
    package = "crutil"
    description = "Take cosmic rays out at the cursor: imedit."


@register
class Crcombine(ImCombine):
    """IRAF's crcombine.cl: imcombine with the parameters that reject cosmic rays."""

    name = "crcombine"
    package = "crutil"
    description = "Combine exposures without their cosmic rays. Preset of imcombine."
    Params = ImCombineParams
    defaults = {"combine": "average", "reject": "crreject", "scale": "mode", "lsigma": 10.0,
                "hsigma": 3.0}
    presets: dict = {}
