"""ccdred's mkskycor, mkskyflat, mkillumcor, mkillumflat and mkfringecor: the frame processed
as ccdproc does, smoothed by core/illum.py, and what each makes of that."""

from __future__ import annotations

import time
from copy import copy
from pathlib import Path

from pydantic import Field, create_model

from ..core import advice
from ..core.registry import register
from ..core.task import Step, TaskParams, TaskResult
from . import ccdred
from .ccdred import CcdProc, CcdProcParams


class _Boxes(TaskParams):
    xboxmin: float = Field(5.0, ge=0, description="Smallest smoothing box in x, at the edges: "
                                                  "pixels, or below 1 a fraction of the "
                                                  "image.")
    xboxmax: float = Field(0.25, ge=0, description="Largest smoothing box in x.")
    yboxmin: float = Field(5.0, ge=0, description="Smallest smoothing box in y, at the "
                                                  "edges.")
    yboxmax: float = Field(0.25, ge=0, description="Largest smoothing box in y.")
    clip: bool = Field(True, description="Leave out of the average what stands out of it?")
    lowsigma: float = Field(2.5, ge=0, description="Low rejection, in rms of the line. At "
                                                   "least 1.")
    highsigma: float = Field(2.5, ge=0, description="High rejection, in rms of the line. At "
                                                    "least 1.")
    divbyzero: float = Field(1.0, description="What a division by zero gives.")


class _All(CcdProcParams, _Boxes):
    """Every parameter of the five."""


#: ccdproc's parameters that these tasks do not use.
UNUSED = {"illumcor", "fringecor", "readcor", "scancor", "illum", "fringe", "readaxis",
          "scantype", "nscan"}


def _params(name: str, doc: str, without: set[str] = frozenset(), **defaults):
    """ccdproc's parameters and the boxes, less what the task does not use."""
    fields: dict = {}
    order = ["input", "output", "inplace", "ccdtype", *_Boxes.model_fields]
    order += [key for key in CcdProcParams.model_fields if key not in order]
    for key in order:
        if key in UNUSED or key in without:
            continue
        info = copy(_All.model_fields[key])
        if key in defaults:
            info.default = defaults[key]
        fields[key] = (info.annotation, info)
    return create_model(name, __base__=TaskParams, __doc__=doc, __module__=__name__, **fields)


SMOOTH = ("A box average over the image, small at the edges and large in the middle: what is "
          "left is how the light falls on the detector, without stars or noise.")


class _Make(CcdProc):
    """What the five have in common."""

    #: ccdproc's steps the task takes, IRAF's set_* calls.
    steps: tuple[str, ...] = ccdred.ALL_STEPS[:6]
    #: The keyword that says it is done.
    flag = ""
    #: What the plan says of the last step.
    makes = ""

    def _whole(self, params) -> _All:
        off = {key: False for key in ("darkcor", "flatcor") if key not in self.steps}
        return _All(**params.model_dump() | off)

    def plan(self, params) -> list[Step]:
        steps = super().plan(self._whole(params))
        return [*steps[:-1],
                Step("smooth", f"{params.xboxmin:g} to {params.xboxmax:g} by "
                               f"{params.yboxmin:g} to {params.yboxmax:g}"
                               + (f", rejecting {params.lowsigma:g} and {params.highsigma:g} "
                                  "sigma" if params.clip else ""), why=SMOOTH),
                Step("make", self.makes), steps[-1]]

    def execute(self, params) -> TaskResult:
        return super().execute(self._whole(params))

    def _execute(self, params, specs, survey) -> TaskResult:
        from ..core import images, mef, provenance

        targets = survey["targets"]
        if not targets:
            advice.fail(f"none of the {len(specs)} images is of type '{params.ccdtype}'",
                        "see their types with ccdlist; --ccdtype '' takes them all")
        if params.inplace and params.output:
            advice.fail("--inplace writes over the inputs, and --output names other files",
                        "give one or the other")
        destinations = [Path(spec.path) for spec in targets] if params.inplace else \
            images.outputs_for(targets, params.output)
        prepared = ccdred._prepare_calibrations(survey, params)
        run = ccdred._RUN.get()
        said, warnings, outputs, history = [], [], [], []
        for spec, destination in zip(targets, destinations, strict=True):
            began = ccdred.iraf_clock(time.time())
            frame = ccdred._Frame.load(spec)
            run.current = str(spec)
            calibration = {key: prepared.get(str(value), value) for key, value in
                           ccdred._calibration_for(frame.header, survey, params).items()}
            steps = ccdred._process(frame, params, survey["instrument"], calibration,
                                    only=self.steps, warnings=warnings)
            done = any(not s.skipped and s.action not in ("variance", "saturation")
                       for s in steps)
            if done:
                ccdred._mark_as(frame.header, "CCDPROC", "CCD processing done")
            ccdred._log_frame(str(spec), str(destination), steps)
            if ccdred._already(frame.header, self.flag):
                steps.append(Step("make", skipped=True, reason=f"{self.flag.upper()} is "
                                                               "already in the header"))
                warnings.append(advice.warn(
                    f"{Path(str(spec)).name} is already marked {self.flag.upper()}, and was "
                    "only copied.", "give the image it was made from"))
            else:
                self._made(frame, params, calibration, str(spec), str(destination), steps,
                           warnings)
            lines = [f"{self.name}: {step.render()}" for step in steps if not step.skipped]
            provenance.stamp_header(frame.header, lines)
            destination.parent.mkdir(parents=True, exist_ok=True)
            data, keep = ccdred._output_type(frame.data, spec, params.pixeltype)
            if params.inplace and params.backup.strip():
                outputs.append(ccdred._backup(str(spec), Path(spec.path),
                                              params.backup.strip()))
            written, notes = mef.save(destination, frame.restacked(data), frame.header,
                                      frame.restacked(frame.var), frame.restacked(frame.dq),
                                      params.uncertainty, params.format, keep_type=keep)
            ccdred._date_mean(destination, frame.header, began)
            outputs += [destination, *written[1:]]
            warnings += [note for note in notes if note not in warnings]
            said += steps
            history += lines
        warnings += prepared.pop("_warnings", [])
        text = "".join(run.said)
        return TaskResult(outputs=[*outputs, *run.plots], history=history,
                          steps=prepared.pop("_steps", []) + said, warnings=warnings,
                          data={"images": len(targets),
                                "instrument": survey["instrument"].name}
                          | ({"stdout": text} if text.strip("\a\n ") else {}))

    # ---------------------------------------------------------------- the pieces

    def _made(self, frame, params, calibration, name, output, steps, warnings) -> None:
        raise NotImplementedError

    def _smooth(self, frame, params, steps):
        """The illumination of the frame and its variance (None without the frame's)."""
        from ..core import illum

        ny, nx = frame.data.shape
        xbox = illum.boxes(params.xboxmin, params.xboxmax, nx)
        ybox = illum.boxes(params.yboxmin, params.yboxmax, ny)
        limits = (params.lowsigma, params.highsigma) if params.clip else None
        found, counts = illum.illumination(frame.data, xbox, ybox, limits)
        var = None
        if frame.var is not None:
            var = illum.illumination(frame.var, xbox, ybox, None)[0].astype(float) / counts
        steps.append(Step("smooth", f"boxes of {xbox[0]} to {xbox[1]} by {ybox[0]} to "
                                    f"{ybox[1]} pixels", why=SMOOTH,
                          before=self.statistics(frame.data), after=self.statistics(found)))
        return found, var

    def _flatfielded(self, frame, name, warnings) -> None:
        if not ccdred._already(frame.header, "flatcor"):
            warnings.append(advice.warn(
                f"{Path(name).name} has not been divided by a flat, so the flat's own "
                "pattern goes into the illumination.",
                "give --flatcor and --flat, or the image ccdproc has corrected"))

    def _zeros(self, count, params, warnings, name) -> None:
        if count:
            warnings.append(advice.warn(
                f"{Path(name).name}: {count} divisions by zero, replaced by "
                f"{params.divbyzero:g}.",
                "look at the image: an illumination has no zeros unless part of the detector "
                "had no light; --trim leaves it out"))

    def _mark(self, frame, kind: str, text: str, output: str, steps, detail: str = "") -> None:
        """The keyword, the image type and the mean, which is of these pixels: a CCDMEAN that
        came with the input's header is of others."""
        from ..core import ccdsections

        header = frame.header
        line = ccdred._mark_as(header, self.flag.upper(), text)
        header[ccdred._instrument().keyword("imagetyp")] = kind
        header["CCDMEAN"] = (ccdred._real_card(ccdsections.mean_of(frame.data)),
                             "mean of the image")
        header["CCDMEANT"] = (ccdred.iraf_clock(time.time()),
                              "when CCDMEAN was computed, IRAF's clock")
        ccdred._RUN.get().log(output, [line])
        steps.append(Step("make", detail or self.makes, after=self.statistics(frame.data)))


def _flat(frame, params, calibration, name):
    """The flat of the frame, over the frame's own pixels, and its mean level."""
    import numpy as np

    from ..core import ccdsections

    given = calibration.get("flat")
    if given is None:
        advice.fail(f"{Path(name).name}: a sky flat needs the flat, and none was given",
                    "give --flat")
    cal = given if isinstance(given, ccdred._Frame) else ccdred._Frame.load(given)
    sec = frame.sections
    cut = ccdsections.cal_region(cal.data.shape, cal.header, sec, Path(str(cal)).name)
    plane = np.asarray(cal.data[cut], np.float32)
    if plane.shape != frame.data.shape:
        advice.fail(f"the flat {Path(str(cal)).name} has not the pixels of "
                    f"{Path(name).name}", "trim both the same way: --trim")
    var = None if cal.var is None else cal.var[cut]
    return cal, plane, var, cal.dq[cut], ccdred._flat_scale(cal, params)


@register
class MkSkyCor(_Make):
    """IRAF's mkskycor, from noao/imred/ccdred/src/t_mkskycor.x. Checked against IRAF 2.18."""

    name = "mkskycor"
    description = "Make an illumination correction from images of blank sky."
    Params = _params("MkSkyCorParams", "IRAF's mkskycor and the ccdproc steps before it.",
                     {"divbyzero"})
    flag = "mkillum"
    makes = "the illumination, for ccdproc --illumcor"

    def _made(self, frame, params, calibration, name, output, steps, warnings) -> None:
        import numpy as np

        self._flatfielded(frame, name, warnings)
        frame.data, frame.var = self._smooth(frame, params, steps)
        frame.dq = np.zeros_like(frame.dq)
        self._mark(frame, "illum", f"Illumination correction created from {name}", output,
                   steps)


@register
class MkIllumCor(_Make):
    """IRAF's mkillumcor, from noao/imred/ccdred/src/t_mkillumcor.x. Checked against IRAF
    2.18."""

    name = "mkillumcor"
    description = "Make an illumination correction from flats, taking the lamp out of them."
    Params = _params("MkIllumCorParams", "IRAF's mkillumcor and the ccdproc steps before it.",
                     {"flatcor", "flat"}, ccdtype="flat")
    steps = ccdred.ALL_STEPS[:5]
    flag = "mkillum"
    makes = "one over the illumination, for ccdproc --illumcor"

    def _made(self, frame, params, calibration, name, output, steps, warnings) -> None:
        import numpy as np

        from ..core import illum

        smooth, var = self._smooth(frame, params, steps)
        frame.data, zeros = illum.reciprocal(smooth, params.divbyzero)
        self._zeros(zeros, params, warnings, name)
        frame.var = None if var is None else np.where(
            smooth == 0, 0.0, var / np.where(smooth == 0, 1.0, smooth.astype(float)) ** 4)
        frame.dq = np.zeros_like(frame.dq)
        self._mark(frame, "illum", f"Illumination correction created from {name}", output,
                   steps)


@register
class MkIllumFlat(_Make):
    """IRAF's mkillumflat, from noao/imred/ccdred/src/t_mkillumft.x. Checked against IRAF
    2.18."""

    name = "mkillumflat"
    description = "Take the large-scale illumination out of flats, leaving the pixels' part."
    Params = _params("MkIllumFlatParams", "IRAF's mkillumflat and the ccdproc steps before "
                     "it.", {"flatcor", "flat"}, ccdtype="flat")
    steps = ccdred.ALL_STEPS[:5]
    flag = "illumflt"
    makes = "the flat over its illumination, at the flat's level"

    def _made(self, frame, params, calibration, name, output, steps, warnings) -> None:
        import numpy as np

        from ..core import illum

        smooth, var = self._smooth(frame, params, steps)
        ybox = illum.boxes(params.yboxmin, params.yboxmax, len(smooth))
        scale = np.float32(ccdred._real_card(illum.mean(smooth, ybox)))
        flat = frame.data
        ratio, zeros = illum.quotient(flat, smooth, params.divbyzero)
        frame.data = ratio * scale if scale != 1 else ratio
        self._zeros(zeros, params, warnings, name)
        if var is not None:
            safe = np.where(smooth == 0, np.inf, smooth.astype(float))
            frame.var = float(scale) ** 2 * (frame.var / safe ** 2
                                             + (flat / safe ** 2) ** 2 * var)
        self._mark(frame, "flat", f"Illumination flat created from {name}", output, steps)


@register
class MkSkyFlat(_Make):
    """IRAF's mkskyflat, from noao/imred/ccdred/src/t_mkskyflat.x. Checked against IRAF
    2.18."""

    name = "mkskyflat"
    description = "Make a sky flat: a flat with the illumination of blank sky images."
    Params = _params("MkSkyFlatParams", "IRAF's mkskyflat and the ccdproc steps before it.",
                     {"divbyzero"})
    flag = "skyflat"
    makes = "the flat times the sky's illumination, for ccdproc --flat"

    def _made(self, frame, params, calibration, name, output, steps, warnings) -> None:
        import numpy as np

        cal, flat, flatvar, quality, scale = _flat(frame, params, calibration, name)
        if ccdred._already(frame.header, "mkillum"):       # mkskycor's, as it is
            sky, var = np.asarray(frame.data, np.float32), frame.var
        else:
            self._flatfielded(frame, name, warnings)
            sky, var = self._smooth(frame, params, steps)
            ccdred._mark_as(frame.header, "MKILLUM",
                            f"Illumination correction created from {name}")
        frame.data = sky * flat
        if scale != 1:
            frame.data = frame.data / scale
        frame.var = None if var is None or flatvar is None else (
            var * flat.astype(float) ** 2 + flatvar * sky.astype(float) ** 2
        ) / float(scale) ** 2
        frame.dq = quality.copy()
        self._mark(frame, "flat", f"Sky flat created from {name} and {cal}", output, steps)


@register
class MkFringeCor(_Make):
    """IRAF's mkfringecor, from noao/imred/ccdred/src/t_mkfringe.x. Checked against IRAF
    2.18."""

    name = "mkfringecor"
    description = "Make a fringe correction from images of blank sky."
    Params = _params("MkFringeCorParams", "IRAF's mkfringecor and the ccdproc steps before "
                     "it.", {"divbyzero"})
    flag = "mkfringe"
    makes = "the sky less its smooth part, for ccdproc --fringecor"

    def _made(self, frame, params, calibration, name, output, steps, warnings) -> None:
        self._flatfielded(frame, name, warnings)
        smooth, var = self._smooth(frame, params, steps)
        frame.data = frame.data - smooth
        if var is not None:
            frame.var = frame.var + var
        self._mark(frame, "fringe", "Fringe correction created", output, steps)
