"""images.imfilter: the median and the mode of a ring around each pixel.

``rmedian``   the median
``rmode``     the mode, 3 x median - 2 x mean
``frmedian``  the median, over a histogram of digitized pixels
``frmode``    the mode, the same way
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult, Template, format_field
from .imfilter import FWHY, REFLECT_FIX, WHY, _pairs, _read, _save

RING = ("A ring leaves out its own centre: a star smaller than the hole does not take part in "
        "the value put in its place, and vanishes. What is larger than the ring stays.")


class _Images(TaskParams):
    input: list[str] = Field(
        ..., description="Images to filter. Globs, @lists, a,b,c and sections work.",
        json_schema_extra={"positional": True})
    output: Template = Field(
        ..., description="One output per input: names, an @list, a directory or a template "
                         "like '%obj%ring%'.",
        json_schema_extra={"positional": True})
    rinner: float = Field(..., ge=0, description="Inner radius of the ring, in pixels, along "
                                                 "its major axis; 0 is a filled ellipse.",
                          json_schema_extra={"positional": True})
    router: float = Field(..., gt=0, description="Outer radius of the ring, in pixels.",
                          json_schema_extra={"positional": True})
    ratio: float = Field(1.0, ge=0, le=1, description="Minor axis of the ring over its major "
                                                      "one; 0 is a line.")
    theta: float = Field(0.0, ge=0, le=180, description="Degrees from the x axis to the major "
                                                        "one, counterclockwise.")


class _Limits(TaskParams):
    zloreject: float | None = Field(None, description="Values below this stay out. Empty: "
                                                      "none.")
    zhireject: float | None = Field(None, description="Values above this stay out. Empty: "
                                                      "none.")
    boundary: Literal["nearest", "constant", "reflect", "wrap"] = Field(
        "nearest", description="What the ring finds past the image's edge.")
    constant: float = Field(0.0, description="The value past the edge with "
                                             "--boundary constant.")
    verbose: bool = Field(True, description="Say what was filtered, as IRAF does.")
    format: Literal["harwood", "iraf"] = format_field()


class RingParams(_Images, _Limits):
    pass


class _Digitized(TaskParams):
    hmin: int = Field(-32768, description="The integer zmin is mapped to.")
    hmax: int = Field(32767, description="The integer zmax is mapped to.")
    zmin: float | None = Field(None, description="The value mapped to hmin. Empty: the "
                                                 "image's minimum.")
    zmax: float | None = Field(None, description="The value mapped to hmax. Empty: the "
                                                 "image's maximum.")
    unmap: bool = Field(True, description="Map the result back to zmin..zmax; off, the output "
                                          "is the histogram's integers.")


class FastRingParams(_Images, _Digitized, _Limits):
    pass


def _printed(value) -> str:
    import numpy as np

    from ..core.iraffmt import printf

    return "INDEF" if value is None else printf(float(np.float32(value)))


class _Ring(Task):
    package = "imfilter"
    modal = False
    fast = False

    def plan(self, params) -> list[Step]:
        shape = f"{params.rinner:g} to {params.router:g} pixels"
        if params.ratio < 1:
            shape += f", ratio {params.ratio:g} at {params.theta:g} degrees"
        steps = []
        if self.fast:
            low = "the minimum" if params.zmin is None else f"{params.zmin:g}"
            high = "the maximum" if params.zmax is None else f"{params.zmax:g}"
            steps.append(Step("digitize", f"{low} to {high} onto {params.hmin} to "
                                          f"{params.hmax}", why=FWHY["digitize"]))
        steps.append(Step("ring", shape, why=RING))
        if self.modal:
            steps.append(Step("mode", "3 x median - 2 x mean", why=WHY["mode"]))
        if params.zloreject is not None or params.zhireject is not None:
            steps.append(Step("reject", f"below {_printed(params.zloreject)}, above "
                                        f"{_printed(params.zhireject)}", why=WHY["reject"]))
        edge = f" {params.constant:g}" if params.boundary == "constant" else ""
        steps.append(Step("boundary", params.boundary + edge, why=WHY["boundary"]))
        steps.append(Step("write", params.output, why=WHY["write"]))
        return steps

    def execute(self, params) -> TaskResult:
        from ..core import ringfilter
        from ..core.convolve import near

        if params.rinner >= params.router:
            advice.fail("Rinner must be less than router.", "give the inner radius first")
        if near(params.ratio, 0) and not any(near(params.theta, t) for t in (0, 90, 180)):
            advice.fail("Cannot make 1D ring filter at given theta.",
                        "with --ratio 0, --theta is 0, 90 or 180")
        word = "modal" if self.modal else "median"
        text, written, warnings, rows = [], [], [], []
        for spec, destination in _pairs(params.input, params.output, "%obj%ring%"):
            frame = _read(spec)
            if params.verbose:
                shape = (f"ratio={params.ratio:0.2f} theta={params.theta:0.1f} "
                         if params.ratio < 1 else "")
                text.append(f"Ring rin={params.rinner:0.1f} rout={params.router:0.1f} {shape}"
                            f"{word} filter {spec} to {destination}")
            constant = frame.constant(params.constant)
            limits = (params.zloreject, params.zhireject)
            row = {"image": str(spec)}
            try:
                kernel = ringfilter.kernel_of(params.rinner, params.router, params.ratio,
                                              params.theta, frame.real.ndim)
                if self.fast:
                    result, low, high = ringfilter.fast2d(
                        frame.real, kernel, self.modal, frame.raw, params.hmin, params.hmax,
                        params.zmin, params.zmax, *limits, params.unmap, params.boundary,
                        constant, frame.section, frame.integer)
                    if params.verbose:
                        text += self._mapped(params, low, high)
                    row |= {"zmin": low, "zmax": high}
                else:
                    result = ringfilter.filter2d(frame.real, kernel, self.modal, *limits,
                                                 params.boundary, constant, frame.section)
            except ringfilter.RingError as error:
                advice.fail(f"Error {word} filtering image: {spec}: {error}",
                            "give a plane of the cube, such as [*,*,1]"
                            if "2D" in str(error) else
                            "make --router larger, or --rinner smaller"
                            if "no pixels" in str(error) else REFLECT_FIX)
            if params.verbose and limits != (None, None):
                text.append(f"    Pixels < {_printed(limits[0])} or > {_printed(limits[1])} "
                            f"excluded from the {word} filter")
            frame.header.add_history(f"{self.name}: ring of {params.rinner:g} to "
                                     f"{params.router:g} over {spec}")
            _save(frame, result, destination, params.format, written, warnings)
            rows.append(row | {"pixels": int(kernel.sum()), "output": str(destination)})
        data: dict = {"rows": rows}
        if text:
            data["text"] = text
        return TaskResult(outputs=written, steps=self.plan(params), data=data,
                          warnings=warnings, history=[f"{self.name}: {len(rows)} image(s)"])

    def _mapped(self, params, low, high) -> list[str]:
        from ..core.convolve import near

        z1 = 1.6e38 if params.zmin is None else params.zmin
        z2 = 1.6e38 if params.zmax is None else params.zmax
        if near(z1, params.hmin) or near(z2, params.hmax):
            return []
        return [f"    Pixels from {_printed(low)} to {_printed(high)} mapped to integers from "
                f"{params.hmin} to {params.hmax}"]


@register
class Rmedian(_Ring, Task[RingParams]):
    """IRAF's rmedian, from images/imfilter/src/rmedian.x. Checked pixel for pixel against IRAF
    2.18."""

    name = "rmedian"
    package = "imfilter"
    description = "Replace each pixel by the median of a ring around it."
    Params = RingParams


@register
class Rmode(_Ring, Task[RingParams]):
    """IRAF's rmode, from images/imfilter/src/rmode.x. Checked pixel for pixel against IRAF
    2.18."""

    name = "rmode"
    package = "imfilter"
    description = "Replace each pixel by the mode of a ring around it."
    Params = RingParams
    modal = True


@register
class Frmedian(_Ring, Task[FastRingParams]):
    """IRAF's frmedian, from images/imfilter/src/frmedian.x. Checked pixel for pixel against
    IRAF 2.18."""

    name = "frmedian"
    package = "imfilter"
    description = "The median of a ring around each pixel, over digitized pixels."
    Params = FastRingParams
    fast = True


@register
class Frmode(_Ring, Task[FastRingParams]):
    """IRAF's frmode, from images/imfilter/src/frmode.x. Checked pixel for pixel against IRAF
    2.18."""

    name = "frmode"
    package = "imfilter"
    description = "The mode of a ring around each pixel, over digitized pixels."
    Params = FastRingParams
    fast = True
    modal = True
