"""images.imfilter: the filters that weigh the pixels around each one and add them.

``convolve``  any kernel, from the command line or a file
``gauss``     a Gaussian, round or elliptical
``gradient``  the slope in one of eight directions
``laplace``   the curvature
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult, Template, format_field
from .imfilter import REFLECT_FIX, _pairs, _read, _save
from .imfilter import WHY as FILTER_WHY

WHY = {
    "kernel": "Each pixel becomes the sum of the pixels around it, each times its number in "
              "the kernel. Numbers that add up to 1 keep the level of the image; numbers that "
              "add up to 0 leave only its changes.",
    "bilinear": "The kernel is a row times a column, so each line is convolved with the row "
                "and then each column with the column: for a kernel of n x n, 2n products a "
                "pixel and not n x n.",
    "gauss": "A star of this shape is what the filter looks like, and noise finer than it is "
             "averaged out. A star of width s comes out with sqrt(s^2 + sigma^2).",
    "gradient": "The three pixels on one side less the three on the other, the middle ones "
                "weighing more: the slope of the image in that direction, in counts a pixel.",
    "laplace": "The pixels around less the pixel itself: 0 on a flat sky and on a slope, and "
               "far from 0 where the slope changes, at an edge or a point.",
}


class _ConvolveParams(TaskParams):
    input: list[str] = Field(
        ..., description="Images to filter. Globs, @lists, a,b,c and sections work.",
        json_schema_extra={"positional": True})
    output: Template = Field(
        ..., description="One output per input: names, an @list, a directory or a template "
                         "like '%obj%fil%'.",
        json_schema_extra={"positional": True})


class _Edges(TaskParams):
    boundary: Literal["nearest", "constant", "reflect", "wrap"] = Field(
        "nearest", description="What the kernel finds past the image's edge.")
    constant: float = Field(0.0, description="The value past the edge with "
                                             "--boundary constant.")
    format: Literal["harwood", "iraf"] = format_field()


class _Convolution(Task):
    """What the four share: a kernel for each image, and its convolution."""

    package = "imfilter"

    def _kernels(self, params, ndim: int):
        """The kernel, its column or None, and whether it is symmetric."""
        raise NotImplementedError

    def _steps(self, params) -> list[Step]:
        raise NotImplementedError

    def plan(self, params) -> list[Step]:
        edge = f" {params.constant:g}" if params.boundary == "constant" else ""
        return [*self._steps(params),
                Step("boundary", params.boundary + edge, why=FILTER_WHY["boundary"]),
                Step("write", params.output,
                     why="In the input's pixel type, as IRAF writes it: an image of integers "
                         "loses the fractions.")]

    def execute(self, params) -> TaskResult:
        from ..core import convolve

        written, warnings, rows = [], [], []
        for spec, destination in _pairs(params.input, params.output, "%obj%fil%"):
            frame = _read(spec)
            try:
                if frame.real.ndim > 2:
                    raise convolve.ConvolveError("Image dimension > 2.")
                kernel, column, radsym = self._kernels(params, frame.real.ndim)
                result = convolve.convolve(frame.real, kernel, column, radsym, params.boundary,
                                           frame.constant(params.constant), frame.section)
            except convolve.ConvolveError as error:
                advice.fail(f"Error convolving image: {spec}: {error}", _fix(str(error)))
            if frame.integer and not warnings:
                warnings.append(advice.note(
                    f"{spec} holds integers, and so does the output: its fractions are lost",
                    "make the input real first, with harwood chpixtype"))
            size = f"{kernel.shape[-1]}x{len(kernel) if column is None else column.size}"
            frame.header.add_history(f"{self.name}: {size} kernel over {spec}")
            _save(frame, result, destination, params.format, written, warnings)
            rows.append({"image": str(spec), "kernel": size, "output": str(destination)})
        return TaskResult(outputs=written, steps=self.plan(params), data={"rows": rows},
                          warnings=warnings, history=[f"{self.name}: {len(rows)} image(s)"])


def _fix(error: str) -> str:
    if "2D gradient" in error:
        return "a 1-D image has the gradients 0 and 180 only"
    if "Kernel dimension" in error:
        return "give a 1-D image a kernel of one row"
    if "dimension" in error:
        return "give a plane of the cube, such as [*,*,1]"
    return REFLECT_FIX


# ---------------------------------------------------------------- convolve

class ConvolveParams(_ConvolveParams, _Edges):
    kernel: str = Field(..., description="The kernel: a text file, or its numbers, as "
                                         "'1 2 1; 2 4 2; 1 2 1'. Rows go from the lowest line "
                                         "up; in a file, from the highest down, as they are "
                                         "seen. With --ykernel, the row of a bilinear one.",
                        json_schema_extra={"positional": True})
    xkernel: str = Field("", description="The row of a bilinear kernel, a file or numbers, "
                                         "when it is not given as the kernel.")
    ykernel: str = Field("", description="The column of a bilinear kernel, a file or numbers.")
    bilinear: bool = Field(False, description="The kernel is a row times a column; --ykernel "
                                              "says so by itself.")
    radsym: bool = Field(False, description="The kernel is symmetric, left to right and up to "
                                            "down: only half of it is read, and it is faster.")
    row_delimiter: str = Field(";", min_length=1, max_length=1,
                               description="The character that ends a row of the kernel.")


@register
class Convolve(_Convolution, Task[ConvolveParams]):
    """IRAF's convolve, from images/imfilter/src/convolve.x, xyconvolve.x and radcnv.x. Checked
    pixel for pixel against IRAF 2.18."""

    name = "convolve"
    package = "imfilter"
    description = "Convolve images with a kernel of your own."
    Params = ConvolveParams

    def _read_kernels(self, params):
        from ..core import convolve

        split = params.bilinear or bool(params.xkernel or params.ykernel)
        row = params.xkernel or params.kernel
        names = (row, params.ykernel) if split else (params.kernel,)
        if not all(n.strip() for n in names):
            advice.fail("the kernel is missing",
                        "give the row, and the column in --ykernel" if split else
                        "give it after the output: a file, or numbers such as "
                        "'1 2 1; 2 4 2; 1 2 1'")
        try:
            kernels = [convolve.read_kernel(n, params.row_delimiter) for n in names]
        except convolve.ConvolveError as error:
            advice.fail(str(error), "write numbers apart by blanks or commas, each row ended "
                                    f"by '{params.row_delimiter}'")
        if split and any(len(k) != 1 for k in kernels):
            advice.fail("the row and the column of a bilinear kernel have one row each",
                        "give a kernel of several rows without --ykernel")
        whole = kernels[0] if not split else kernels[1].T * kernels[0]
        if params.radsym and not convolve.symmetric(whole):
            advice.fail("the kernel is not symmetric, and --radsym reads only half of it",
                        "leave --radsym out")
        return kernels[0], (kernels[1].ravel() if split else None), params.radsym

    def _kernels(self, params, ndim: int):
        return self._read_kernels(params)

    def _steps(self, params) -> list[Step]:
        kernel, column, _ = self._read_kernels(params)
        if column is None:
            return [Step("kernel", f"{kernel.shape[1]}x{kernel.shape[0]}, sum "
                                   f"{float(kernel.sum()):g}", why=WHY["kernel"])]
        return [Step("kernel", f"{kernel.size}x{column.size}, sum "
                               f"{float(kernel.sum() * column.sum()):g}", why=WHY["kernel"]),
                Step("bilinear", "lines, then columns", why=WHY["bilinear"])]


# ------------------------------------------------------------------- gauss

class GaussParams(_ConvolveParams, _Edges):
    sigma: float = Field(..., gt=0, description="Sigma of the Gaussian along its major axis, "
                                                "in pixels: the FWHM / 2.355.",
                         json_schema_extra={"positional": True})
    ratio: float = Field(1.0, ge=0, le=1, description="Sigma of the minor axis over the major "
                                                      "one's; 0 is a Gaussian in one "
                                                      "direction.")
    theta: float = Field(0.0, ge=0, le=180, description="Degrees from the x axis to the major "
                                                        "one, counterclockwise.")
    nsigma: float = Field(4.0, gt=0, description="Sigmas the kernel goes out to.")
    bilinear: bool = Field(True, description="Convolve lines and then columns, when the axes "
                                             "are the image's. It is faster, and its corners "
                                             "go beyond --nsigma.")


@register
class Gauss(_Convolution, Task[GaussParams]):
    """IRAF's gauss, from images/imfilter/src/t_gauss.x. Checked pixel for pixel against IRAF
    2.18."""

    name = "gauss"
    package = "imfilter"
    description = "Smooth images with a Gaussian."
    Params = GaussParams

    def _kernels(self, params, ndim: int):
        from ..core import convolve

        if params.ratio == 0 and not any(convolve.near(params.theta, t) for t in (0, 90, 180)):
            advice.fail("Cannot make 1D Gaussian at given theta.",
                        "with --ratio 0, --theta is 0, 90 or 180")
        return convolve.gauss_kernels(params.sigma, params.ratio, params.theta, params.nsigma,
                                      params.bilinear, ndim)

    def _steps(self, params) -> list[Step]:
        kernel, column, _ = self._kernels(params, 2)
        size = f"{kernel.shape[-1]}x{len(kernel) if column is None else column.size}"
        shape = f"sigma {params.sigma:g}"
        if params.ratio < 1:
            shape += f", ratio {params.ratio:g} at {params.theta:g} degrees"
        steps = [Step("kernel", f"{shape}, {size}", why=WHY["gauss"])]
        if column is not None:
            steps.append(Step("bilinear", "lines, then columns", why=WHY["bilinear"]))
        return steps


# ----------------------------------------------------- gradient and laplace

class GradientParams(_ConvolveParams, _Edges):
    gradient: Literal["0", "45", "90", "135", "180", "225", "270", "315"] = Field(
        ..., description="The direction, in degrees from the x axis: positive where the image "
                         "rises that way.", json_schema_extra={"positional": True})


@register
class Gradient(_Convolution, Task[GradientParams]):
    """IRAF's gradient, from images/imfilter/src/t_gradient.x. Checked pixel for pixel against
    IRAF 2.18."""

    name = "gradient"
    package = "imfilter"
    description = "The slope of images in one of eight directions."
    Params = GradientParams

    def _kernels(self, params, ndim: int):
        from ..core import convolve

        return convolve.gradient_kernel(int(params.gradient), ndim), None, False

    def _steps(self, params) -> list[Step]:
        return [Step("gradient", f"3x3, {params.gradient} degrees", why=WHY["gradient"])]


class LaplaceParams(_ConvolveParams, _Edges):
    laplace: Literal["xycentral", "diagonals", "xyall", "xydiagonals"] = Field(
        "xycentral", description="The pixels taken around each one: the four at its sides, "
                                 "the four at its corners, the three lines and columns, or "
                                 "both of the first two.")


@register
class Laplace(_Convolution, Task[LaplaceParams]):
    """IRAF's laplace, from images/imfilter/src/t_laplace.x. Checked pixel for pixel against
    IRAF 2.18."""

    name = "laplace"
    package = "imfilter"
    description = "The curvature of images: edges and points."
    Params = LaplaceParams

    def _kernels(self, params, ndim: int):
        from ..core import convolve

        return convolve.laplace_kernel(params.laplace, ndim), None, True

    def _steps(self, params) -> list[Step]:
        return [Step("laplace", f"3x3, {params.laplace}", why=WHY["laplace"])]
