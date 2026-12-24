"""bias: imred.bias, the overscan of a frame fitted and taken off, one image at a time.

``colbias``    a bias for each line, from the bias columns
``linebias``   a bias for each column, from the bias lines

ccdproc does the same as one of its steps, and marks the header. These two are the plain
operation: they ask for nothing in the header and leave no mark that ccdproc would read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult

WHY = {
    "columns": "Each line has its own bias: the bias columns were read out with no light, "
               "so the average of a line's bias pixels is the zero of that line.",
    "lines": "Each column has its own bias: the bias lines were read out with no light, so "
             "the average of a column's bias pixels is the zero of that column.",
    "fit": "The averages are noisy, and taking them off as they are would print that noise "
           "along the image. The fit keeps what varies slowly and leaves the noise out.",
    "subtract": "The fit goes from every pixel of the trimmed image, which is written in "
                "real.",
}


class _BiasParams(TaskParams):
    input: list[str] = Field(..., description="Images to correct, whole: the sections go in "
                                              "--bias and --trim.",
                             json_schema_extra={"positional": True})
    output: list[str] = Field(..., description="Output images, one each; the input itself "
                                               "to replace it.",
                              json_schema_extra={"positional": True})
    bias: str = Field("[]", description="Where the bias is, as '[1025:1056,*]'. Empty: the "
                                        "whole image.")
    trim: str = Field("[]", description="What is written, as '[1:1024,*]'. Empty: the whole "
                                        "image.")
    median: bool = Field(False, description="The median of the bias pixels, not their "
                                            "average.")
    interactive: bool = Field(False, description="Fit by hand in the icfit window (IRAF's "
                                                 "interactive=yes).")
    cursor: str = Field("", description="The fits' keys from a file, 'x y 1 key' or "
                                        "':command' a line, each fit up to its q -- IRAF's "
                                        "graphics cursor file.")
    function: Literal["spline3", "legendre", "chebyshev", "spline1"] = Field(
        "spline3", description="The fitting function.")
    order: int = Field(1, ge=1, description="Order: polynomial terms, or spline pieces.")
    low_reject: float = Field(3.0, ge=0.0, description="Low rejection, in sigmas. 0: none.")
    high_reject: float = Field(3.0, ge=0.0, description="High rejection, in sigmas. "
                                                        "0: none.")
    niterate: int = Field(1, ge=0, description="Rejection iterations.")
    logfiles: str = Field("", description="Files the fits are written to, separated by "
                                          "commas; STDOUT to print them.")


def _section(text: str, shape, image: str, what: str):
    """A section, as slices that keep both axes."""
    from ..core import pixels

    inside = "".join(text.split()).strip("[]")
    if not inside:
        return slice(None), slice(None)
    try:
        cut = pixels.parse_section(inside, shape)
    except ValueError as error:
        advice.fail(f"{image}: {error}",
                    f"write --{what} as '[x1:x2,y1:y2]', inside the image's {shape[1]} x "
                    f"{shape[0]} pixels")
    return tuple(slice(c, c + 1) if isinstance(c, int) else c for c in cut)


def _fit(params, spec: dict, x, z, length: int, title: str, xlabel: str):
    """icg_fit when it is by hand, and ic_fit over the whole axis."""
    import numpy as np

    from ..core import icfit, icfitbits, icfitsession
    from .longslit import _keys

    weights = np.ones(x.size, np.float32)
    if params.interactive or params.cursor:
        fitspec, over = icfit.FitSpec(**spec), (1.0, float(length))
        if params.cursor:
            session = icfitsession.IcfitSession(x.astype(float), z.astype(float), fitspec,
                                                weights, title, xlabel, "Bias", xrange=over)
            session.run_commands("\n".join(_keys(params.cursor)))
        else:
            from ..viewer import icfit_panel

            session = icfit_panel.make(x.astype(float), z.astype(float), fitspec, title,
                                       weights, xlabel, "Bias", over)
        spec = {key: getattr(session.spec, key) for key in spec}
        weights = np.asarray(session.fitted_wts, np.float32)
    ic = icfitbits.Ic(**spec)
    curve = icfitbits.fit(ic, x, z, weights, (np.float32(1), np.float32(length)))
    return spec, ic, curve, weights


def _run(params: _BiasParams, axis: int, task: str):
    """colbias.x (axis 2: a value for each line) and linebias.x (axis 1)."""
    import numpy as np

    from ..core import fit1d, images, imsum, iraffmt, mef, pixels
    from .imfit import _output, _pairs
    from .longslit import _forget

    _forget(params.cursor)
    ins, given, outs = _pairs(params.input, params.output)
    spec = {"function": params.function, "order": params.order, "sample": "*",
            "naverage": 1, "low_reject": params.low_reject,
            "high_reject": params.high_reject, "niterate": params.niterate, "grow": 0.0}
    logs = [name.strip() for name in params.logfiles.split(",") if name.strip()]
    written, warnings, rows, text = [], [], [], []
    for inspec, name, output in zip(ins, given, outs, strict=True):
        if inspec.section:
            advice.fail(f"{name}: image sections are not allowed",
                        "give the image's name, and the part to write in --trim")
        hdul, hdu = images.open_hdu(inspec)
        try:
            stored, header = np.array(hdu.data), images.inherited(hdul, hdu)
        finally:
            hdul.close()
        if stored.ndim != 2:
            advice.fail(f"{name} is not a 2-D image",
                        "take one plane out first, with imcopy")
        full = imsum.convert(imsum.ieee_in(stored), np.float32)
        strip = _section(params.bias, stored.shape, name, "bias")
        cut = _section(params.trim, stored.shape, name, "trim")
        lines = full[strip] if axis == 2 else full[strip].T
        n = lines.shape[1]
        if params.median:
            z = lines[:, 0] if n <= 2 else np.sort(lines, axis=1)[:, (n + 1) // 2 - 1]
        else:
            z = np.add.accumulate(lines, axis=1, dtype=np.float32)[:, -1] / np.float32(n)
        z = np.ascontiguousarray(z, np.float32)

        length = stored.shape[2 - axis]
        every = np.arange(1, length + 1, dtype=np.float32)
        x = every[strip[2 - axis]]
        title = f"{task} {name}"
        spec, ic, curve, weights = _fit(params, spec, x, z, length, title,
                                        "Line" if axis == 2 else "Column")
        warnings += [advice.warn(f"{name}: {said}", "lower --order, or widen the bias "
                                                    "section") for said in ic.messages]
        level = fit1d.evaluate(curve, every[cut[2 - axis]])
        out = full[cut] - (level[:, None] if axis == 2 else level[None, :])
        pixels.section_header(header, pixels.section_geometry(cut, stored.shape))
        header.add_history(f"{task}: bias {params.bias}, {spec['function']} order "
                           f"{spec['order']}, trim {params.trim}")
        path, section = _output(output)
        if section:
            advice.fail(f"{output}: image sections are not allowed",
                        "give the image's name, and the part to write in --trim")
        if logs:
            when = iraffmt.cnvtime()
            entry = ["", f"{task.upper()}:  {when}", f"input = {name}{params.trim}",
                     f"output = {output}", f"bias = {name}{params.bias}",
                     *(["Median of bias section used."] if params.median else []),
                     *_fit_log(ic, curve, x, z, weights, title, when)]
            for log in logs:
                if log == "STDOUT":
                    text += entry
                    continue
                with open(log, "a", encoding="utf-8") as handle:
                    handle.write("\n".join(entry) + "\n")
        files, notes = mef.save(path, out.astype(np.float32), header, None, None,
                                keep_type=True)
        warnings += notes
        written += files
        rows.append({"input": name, "output": output, "bias": float(np.mean(level)),
                     "rejected": int(ic.nreject)})
    written += [Path(log) for log in logs if log != "STDOUT"]
    return written, warnings, rows, text


def _fit_log(ic, curve, x, z, weights, title: str, when: str) -> list[str]:
    """ic_show and ic_errors, what the log has of the fit."""
    from ..core import icfitbits

    return (icfitbits.parameters(ic, title, when)
            + icfitbits.errors(ic, curve, x, z, weights))


class _Bias(Task[_BiasParams]):
    axis = 2

    def plan(self, params: _BiasParams) -> list[Step]:
        whole = {"", "[]"}
        return [Step("bias", ("median" if params.median else "average") + " of "
                     + ("the whole image" if params.bias in whole else params.bias),
                     why=WHY["columns" if self.axis == 2 else "lines"]),
                Step("fit", f"{params.function} order {params.order}"
                     + (" by hand" if params.interactive or params.cursor else ""),
                     why=WHY["fit"]),
                Step("subtract", ", ".join(params.output)
                     + ("" if params.trim in whole else f", trimmed to {params.trim}"),
                     why=WHY["subtract"])]

    def execute(self, params: _BiasParams) -> TaskResult:
        written, warnings, rows, text = _run(params, self.axis, self.name)
        data: dict = {"rows": rows}
        if text:
            data["text"] = text
        return TaskResult(outputs=written, steps=self.plan(params), data=data,
                          warnings=warnings, history=[f"{self.name}: {len(rows)} image(s)"])


class ColbiasParams(_BiasParams):
    pass


class LinebiasParams(_BiasParams):
    pass


@register
class Colbias(_Bias):
    """IRAF's colbias, from noao/imred/bias/colbias.x: the bias columns averaged line by
    line, ICFIT along the lines, and the fit subtracted. Checked pixel for pixel against
    IRAF 2.18."""

    name = "colbias"
    package = "bias"
    description = "Fit the bias columns and take the bias off each line."
    Params = ColbiasParams
    axis = 2


@register
class Linebias(_Bias):
    """IRAF's linebias, from noao/imred/bias/linebias.x: colbias turned on its side.
    Checked pixel for pixel against IRAF 2.18."""

    name = "linebias"
    package = "bias"
    description = "Fit the bias lines and take the bias off each column."
    Params = LinebiasParams
    axis = 1
