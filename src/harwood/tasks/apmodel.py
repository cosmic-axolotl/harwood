"""apextract's tasks that keep the frame two-dimensional.

``apfit``       the model of each spectrum, or the frame less it, or over it
``apnormalize`` each spectrum's slow shape along the dispersion taken off a flat
``apflatten``   that and its profile across the slit
``apmask``      a mask of the pixels in the apertures
``apnoise``     the scatter about the model, against the detector's gain and read noise

Each finds, sizes and traces its apertures as apall does, with IRAF's switches.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step
from .apextract import FUNCTIONS, ApAll, ApStepParams, _header_value

WHY = {
    "model": "The spectrum times its profile across the slit is the frame as the star alone "
             "would leave it. The profile is smoothed along the dispersion, so what one "
             "pixel does by itself is not in it.",
    "fit": "The model itself, zero between the apertures: what to subtract to see what the "
           "spectra were covering.",
    "difference": "The frame less the model: cosmic rays, sky lines and faint neighbours "
                  "stand out where the star was.",
    "ratio": "The frame over the model and its sky: each pixel's own sensitivity, where the "
             "spectrum is bright enough to say. Below the floor, and outside the apertures, "
             "it is 1.",
    "smooth": "A smooth curve through each spectrum along the dispersion, the lamp's colour "
              "and the spectrograph's response. What is narrower than the curve stays in "
              "the flat, so the order decides what counts as the lamp.",
    "normalize": "Each aperture over its smooth spectrum: the profile across the slit stays, "
                 "with the pixels' sensitivities, and the pixels outside are 1. Dividing by "
                 "it takes out the profile too.",
    "flatten": "Each aperture over its smooth spectrum times its profile: only the pixels' "
               "own sensitivities are left, about 1, and it can divide any frame taken "
               "through the same apertures without changing its spectra's shapes.",
    "mask": "The pixels inside the apertures are 1 and the others 0, following each trace. "
            "The buffer widens the apertures, or narrows them when it is negative.",
    "noise": "How far the pixels scatter about the model, in bins of brightness. A detector "
             "should scatter by the root of (readnoise/gain)^2 + counts/gain: above it at "
             "every level the gain or the read noise is wrong, above it only where it is "
             "bright the profile does not follow the spectrum, or it needs flat-fielding.",
}


def _output(what: str, suffix: str) -> Any:
    return Field(None, description=f"Where to write {what}. Left out, this run's own "
                                   f"directory, as <frame>{suffix}.",
                 json_schema_extra={"positional": True})


def _floor(what: str) -> Any:
    return Field(10.0, description=what + " In counts, or in electrons with a gain and "
                                          "variance weights. IRAF calls it threshold, which "
                                          "here is the centring's.")


class _ModelParams(ApStepParams):
    extract: bool = Field(False, description="Extract the spectra too, as apall does? They "
                                             "go to this run's directory.")


class _FitsSpectrum(_ModelParams):
    """The smooth curve through each spectrum, apnormalize's and apflatten's."""

    fitspec: bool = Field(False, description="Choose the fit by hand, spectrum by spectrum?")
    f_function: FUNCTIONS = Field("legendre", description="Function fitted along each "
                                                        "spectrum.")
    f_order: int = Field(1, ge=1, description="Its order. 1 is a constant, IRAF's default, "
                                              "and leaves the lamp's colour in the flat.")
    f_sample: str = Field("*", description="Its sample regions.")
    f_naverage: int = Field(1, description="Points averaged (negative: median) before it.")
    f_niterate: int = Field(0, ge=0, description="Its rejection iterations.")
    f_low_reject: float = Field(3.0, ge=0, description="Rejected below it, in sigmas.")
    f_high_reject: float = Field(3.0, ge=0, description="Rejected above it, in sigmas.")
    f_grow: float = Field(0.0, ge=0, description="Its rejection growing radius.")


class _Model(ApAll):
    """What the five share: the apertures, by apall's steps, and the extraction behind."""

    package = "apextract"
    presets: ClassVar[dict] = {}
    names_spectra = False
    #: Whether the model needs the profile: variance weights, as IRAF forces them.
    profiles = True

    def plan(self, params) -> list[Step]:
        return [*super().plan(params), *self.steps(params)]

    def steps(self, params) -> list[Step]:
        raise NotImplementedError

    def make(self, params, work) -> list[Path]:
        """The task's own product; `work` is a _Work."""
        raise NotImplementedError

    def _after(self, params, frame, dispaxis, apertures, line, steps,
               warnings) -> list[Path]:
        from ..core import mef

        stored, header, var, quality = mef.load(params.input)
        # A negative beam is a broken fibre: nothing to model, but still pixels to mask.
        wanted = [a for a in apertures if self.profiles is None or a.beam is None
                  or a.beam >= 0]
        if not wanted:
            advice.fail("Every aperture has a negative beam, which says not to extract it",
                        "correct the beams in --apidtable")
        work = _Work(frame, dispaxis, wanted, header, var, quality,
                     {step.action: step for step in steps}, warnings)
        if self.profiles is not None:
            work.extract(params, self.profiles)
        return self.make(params, work)


class _Work:
    """A frame, its apertures and their extraction, and how to write what comes of them."""

    def __init__(self, frame, dispaxis, apertures, header, var, quality, by_action, warnings):
        self.frame, self.dispaxis, self.apertures = frame, dispaxis, apertures
        self.header, self.var, self.quality = header, var, quality
        self.by_action, self.warnings = by_action, warnings
        self.results: list = []
        self.gain, self.readnoise = 1.0, 0.0

    def extract(self, params, profiles: bool) -> None:
        from ..core import apextract

        gain = _header_value(params.gain, self.header, "gain")
        self.readnoise = _header_value(params.readnoise, self.header, "readnoise")
        weights = "variance" if profiles or params.clean else params.weights
        self.gain = gain if weights == "variance" else 1.0
        self.results = apextract.extract(
            self.frame, self.apertures, background=params.background, skybox=params.skybox,
            weights=weights, pfit=params.pfit, clean=params.clean,
            saturation=params.saturation, readnoise=self.readnoise, gain=gain,
            lsigma=params.lsigma, usigma=params.usigma, nclean=params.nclean,
            niterate=params.niterate, polysep=params.polysep, polyorder=params.polyorder,
            models=True)

    def smooth(self, params, name: str) -> list:
        """ap_fitspec of every spectrum; a fit chosen by hand is where the next starts."""
        import numpy as np

        from ..core import apmodel, icfit

        spec = icfit.FitSpec(**{key: getattr(params, f"f_{key}") for key in (
            "function", "order", "sample", "naverage", "niterate", "low_reject",
            "high_reject", "grow")})
        x = np.arange(1.0, self.frame.shape[0] + 1)
        curves, worst = [], 0.0
        for ap, result in zip(self.apertures, self.results, strict=True):
            if params.fitspec:
                from ..viewer.icfit_panel import run as run_icfit

                fit = run_icfit(x, np.asarray(result.spec, float), spec,
                                title=f"{name} · aperture {ap.number} of {params.input}",
                                xlabel="along the dispersion (pixels)", ylabel="counts",
                                xrange=(1.0, float(x.size)))
                spec = fit.spec
            else:
                fit = apmodel.smooth(result.spec, spec)
            if fit.model is None:
                advice.fail(f"aperture {ap.number} of {params.input}: {fit.message}",
                            "look at --f-sample and --f-order")
            curves.append(np.asarray(fit(x), np.float32))
            level = float(np.abs(np.mean(curves[-1]))) or 1.0
            worst = max(worst, fit.rms / level)
        self.by_action["smooth"].measured = {
            "rms": f"up to {100 * worst:.2f}% of the spectrum"}
        if params.f_order == 1 and not params.fitspec and worst > 0.05:
            self.warnings.append(advice.warn(
                f"{params.input}: a constant is left {100 * worst:.0f}% from the spectrum, so "
                "the lamp's colour stays in the flat",
                "raise --f-order until the curve follows the lamp, or choose it by hand with "
                "--fitspec"))
        return curves

    def oriented(self, image):
        return image.T if self.dispaxis == 1 else image

    def write(self, params, image, suffix: str, factor=None, model: bool = False,
              line: str = "") -> list[Path]:
        """The image as the frame lies. Its variance is the frame's by the square of
        what `factor` finds each pixel was multiplied by; a model has none."""
        import numpy as np

        from ..core import mef, output, provenance

        var = self.var
        if model:
            var = None
        elif var is not None and factor is not None:
            var = var * self.oriented(factor(self.frame.shape)).astype(float) ** 2
        for key in ("BSCALE", "BZERO"):
            self.header.remove(key, ignore_missing=True)
        provenance.stamp_header(self.header, [line])
        destination = params.output or output.named_for(params.input, f"{suffix}.fits")
        written, _ = mef.save(destination, self.oriented(image), self.header, var,
                              self.quality if np.any(self.quality) and not model else None)
        return [Path(w) for w in written]


def _factor(function):
    """What `function` multiplies each pixel by: 0 where it writes a constant."""
    import numpy as np

    def of(shape):
        ones = np.ones(shape, dtype=np.float32)
        return function(2 * ones) - function(ones)

    return of


# ------------------------------------------------------------------- apfit


class ApFitParams(_ModelParams):
    output: Path | None = _output("the result", ".fit, .diff or .ratio.fits")
    fittype: Literal["fit", "difference", "ratio"] = Field(
        "difference", description="What to write: the model, the frame less the model, or the "
                                  "frame over the model.",
        json_schema_extra={"positional": True})
    floor: float | None = _floor("ratio: the least model to divide by; below it the ratio is "
                                 "1.")


@register
class ApFit(_Model):
    """IRAF's apfit, noao/twodspec/apextract/apfit.x. Checked against IRAF 2.18."""

    name = "apfit"
    description = "Model the spectra of a frame, and subtract or divide by the model."
    Params = ApFitParams
    defaults: ClassVar[dict] = {"extract": False}

    def steps(self, params: ApFitParams) -> list[Step]:
        return [Step("model", f"{params.pfit}, gain {params.gain}, read noise "
                              f"{params.readnoise}", why=WHY["model"]),
                Step(params.fittype, str(params.output or "this run's directory"),
                     why=WHY[params.fittype])]

    def make(self, params: ApFitParams, work) -> list[Path]:
        import numpy as np

        from ..core import apmodel

        frame, aps, results, gain = work.frame, work.apertures, work.results, work.gain
        line = f"apfit: {params.fittype} of {params.input}, {len(aps)} apertures"
        inside = apmodel.mask(aps, *frame.shape)
        step = work.by_action[params.fittype]
        if params.fittype == "fit":
            image = apmodel.fitted(aps, results, frame.shape, gain)
            step.measured = {"brightest": f"{float(image.max()):.1f} counts"}
            return work.write(params, image, ".fit", model=True, line=line)
        if params.fittype == "difference":
            image = apmodel.difference(frame, aps, results, gain)
            step.measured = {"scatter left": f"{float(np.std(image[inside])):.2f} counts"}
            return work.write(params, image, ".diff", line=line)
        spectra = [r.spec for r in results]

        def over(data):
            return apmodel.ratio(data, aps, results, spectra, gain, params.floor)

        image = over(frame)
        work.header["CCDMEAN"] = 1.0
        step.measured = {"scatter": f"{float(np.std(image[inside])):.4f}"}
        return work.write(params, image, ".ratio", _factor(over), line=line)


# ------------------------------------------------------------- apnormalize


class ApNormalizeParams(_FitsSpectrum):
    output: Path | None = _output("the normalized frame", ".norm.fits")
    cennorm: bool = Field(False, description="Make the centre of each aperture 1, instead of "
                                             "its mean across?")
    floor: float | None = _floor("The least level to divide by: fainter spectra are divided "
                                 "by it.")


@register
class ApNormalize(_Model):
    """IRAF's apnormalize, ap_lnorm and ap_cnorm in apfit.x. Checked against IRAF 2.18."""

    name = "apnormalize"
    description = "Divide each spectrum of a flat by a smooth fit along the dispersion."
    Params = ApNormalizeParams
    defaults: ClassVar[dict] = {"extract": False}
    profiles = False

    def steps(self, params: ApNormalizeParams) -> list[Step]:
        return [Step("smooth", f"{params.f_function} order {params.f_order}"
                               + (", by hand" if params.fitspec else ""), why=WHY["smooth"]),
                Step("normalize", str(params.output or "this run's directory"),
                     why=WHY["normalize"])]

    def make(self, params: ApNormalizeParams, work) -> list[Path]:
        from ..core import apmodel

        frame, aps, gain = work.frame, work.apertures, work.gain
        divisors = apmodel.levels(frame, aps, work.smooth(params, "apnormalize"), gain,
                                  params.cennorm, params.floor)

        def over(data):
            return apmodel.normalized(data, aps, divisors, gain, work.dispaxis == 1)

        image = over(frame)
        work.header["CCDMEAN"] = 1.0
        inside = image[apmodel.mask(aps, *frame.shape)]
        work.by_action["normalize"].measured = {
            "range": f"{float(inside.min()):.3f} to {float(inside.max()):.3f}"}
        return work.write(params, image, ".norm", _factor(over),
                          line=f"apnormalize: {params.input}, {len(aps)} apertures, "
                               f"{params.f_function} order {params.f_order}")


# --------------------------------------------------------------- apflatten


class ApFlattenParams(_FitsSpectrum):
    output: Path | None = _output("the flat", ".flat.fits")
    floor: float | None = _floor("The least model to divide by; below it the flat is 1.")


@register
class ApFlatten(_Model):
    """IRAF's apflatten, ap_lflat and ap_cflat in apfit.x. Checked against IRAF 2.18."""

    name = "apflatten"
    description = "Take the spectra and their profiles off a flat, leaving the pixels'."
    Params = ApFlattenParams
    defaults: ClassVar[dict] = {"extract": False}

    def steps(self, params: ApFlattenParams) -> list[Step]:
        return [Step("model", f"{params.pfit}, gain {params.gain}, read noise "
                              f"{params.readnoise}", why=WHY["model"]),
                Step("smooth", f"{params.f_function} order {params.f_order}"
                               + (", by hand" if params.fitspec else ""), why=WHY["smooth"]),
                Step("flatten", str(params.output or "this run's directory"),
                     why=WHY["flatten"])]

    def make(self, params: ApFlattenParams, work) -> list[Path]:
        import numpy as np

        from ..core import apmodel

        frame, aps, gain = work.frame, work.apertures, work.gain
        curves = work.smooth(params, "apflatten")

        def over(data):
            return apmodel.ratio(data, aps, work.results, curves, gain, params.floor)

        image = over(frame)
        work.header["CCDMEAN"] = 1.0
        inside = image[apmodel.mask(aps, *frame.shape)]
        work.by_action["flatten"].measured = {
            "scatter": f"{100 * float(np.std(inside)):.2f}%",
            "left at 1": f"{100 * float(np.mean(inside == 1)):.1f}% of the apertures"}
        return work.write(params, image, ".flat", _factor(over),
                          line=f"apflatten: {params.input}, {len(aps)} apertures, "
                               f"{params.f_function} order {params.f_order}")


# ------------------------------------------------------------------ apmask


class ApMaskParams(_ModelParams):
    output: Path | None = Field(
        None, description="The mask: a .pl, IRAF's, or a .fits. Left out, this run's own "
                          "directory, as <frame>.pl.", json_schema_extra={"positional": True})
    buffer: float = Field(0.0, description="Pixels added to each side of the apertures; "
                                           "negative, taken off.")


@register
class ApMask(_Model):
    """IRAF's apmask, noao/twodspec/apextract/apmask.x. Checked against IRAF 2.18."""

    name = "apmask"
    description = "Make a mask of the pixels inside the apertures."
    Params = ApMaskParams
    defaults: ClassVar[dict] = {"extract": False, "recenter": False, "resize": False}
    profiles = None

    def steps(self, params: ApMaskParams) -> list[Step]:
        return [Step("mask", f"{params.output or 'this run' + chr(39) + 's directory'}, "
                             f"buffer {params.buffer:g} px", why=WHY["mask"])]

    def make(self, params: ApMaskParams, work) -> list[Path]:
        import numpy as np

        from ..core import apmodel, images, output, plio

        inside = work.oriented(apmodel.mask(work.apertures, *work.frame.shape, params.buffer))
        work.by_action["mask"].measured = {
            "pixels": f"{int(inside.sum())}, {100 * float(inside.mean()):.1f}% of the frame"}
        path = Path(params.output or output.named_for(params.input, ".pl"))
        path.parent.mkdir(parents=True, exist_ok=True)
        if images.is_fits_name(path):
            from astropy.io import fits

            fits.PrimaryHDU(inside.astype(np.int16), work.header).writeto(path,
                                                                          overwrite=True)
            return [path]
        return [plio.write(path, inside.astype(np.int32),
                           title=f"Aperture mask for {params.input}")]


# ----------------------------------------------------------------- apnoise


class ApNoiseParams(_ModelParams):
    output: Path | None = _output("the table of the scatter", ".noise.txt")
    dmin: float = Field(0.0, description="Where the first bin begins, in counts of the "
                                         "model.")
    dmax: float | None = Field(None, description="Where the last ends. Left out, the "
                                                 "brightest pixel of the model.")
    nbins: int = Field(20, ge=1, description="How many bins.")
    device: str = Field("", description="The graph: stdgraph (the window) or a file.svg. "
                                        "Empty: none.")


@register
class ApNoise(_Model):
    """IRAF's apnoise, noao/twodspec/apextract/apnoise.x. Checked against IRAF 2.18."""

    name = "apnoise"
    description = "Measure the noise about the spectra's model, bin by bin of brightness."
    Params = ApNoiseParams
    defaults: ClassVar[dict] = {"extract": False}

    def steps(self, params: ApNoiseParams) -> list[Step]:
        return [Step("model", f"{params.pfit}, gain {params.gain}, read noise "
                              f"{params.readnoise}", why=WHY["model"]),
                Step("noise", f"{params.nbins} bins from {params.dmin:g} to "
                              + (f"{params.dmax:g}" if params.dmax is not None
                                 else "the brightest"), why=WHY["noise"])]

    def make(self, params: ApNoiseParams, work) -> list[Path]:
        import numpy as np

        from ..core import apmodel, output

        frame, aps, results, gain = work.frame, work.apertures, work.results, work.gain
        dmax = params.dmax
        if dmax is None:
            dmax = max(float(np.max(np.asarray(r.spec)[:, None] * r.model[0]
                                    + (0 if r.model[2] is None else r.model[2])))
                       for r in results) / gain * (1 + 1e-6)
        if dmax == params.dmin:
            advice.fail(f"the bins begin and end at {dmax:g}", "give --dmin and --dmax apart")
        found = apmodel.noise(frame, aps, results, params.dmin, dmax, params.nbins, gain)
        model = apmodel.expected(found.value, gain, work.readnoise)
        rows = ["#    counts      sigma      error   expected  pixels"]
        for v, s, e, m, n in zip(found.value, found.sigma, found.error, model, found.pixels,
                                 strict=True):
            measured = f"{s:10.4g} {e:10.4g}" if n > 10 else f"{'-':>10} {'-':>10}"
            rows.append(f"{v:11.5g} {measured} {m:10.4g} {n:7d}")
        path = Path(params.output or output.named_for(params.input, ".noise.txt"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# apnoise: {params.input}, gain {gain:g} e-/count, read noise "
                        f"{work.readnoise:g} e-\n" + "\n".join(rows) + "\n", encoding="utf-8")
        good = found.pixels > 10
        if not good.any():
            advice.fail(f"no bin from {params.dmin:g} to {dmax:g} has more than ten pixels",
                        "use fewer --nbins, or look at --dmin and --dmax")
        excess = float(np.median(found.sigma[good] / np.maximum(model[good], 1e-30)))
        work.by_action["noise"].measured = {
            "bins": int(good.sum()), "measured over expected": f"{excess:.2f}"}
        if work.gain == 1.0 and work.readnoise == 0.0:
            work.warnings.append(advice.warn(
                "the expected noise is for a gain of 1 and no read noise",
                "give --gain and --readnoise, as numbers or as the header's keywords"))
        drawn = self._graph(params, found, model, good, gain,
                            work.readnoise) if params.device else None
        return [path, *([Path(drawn)] if drawn else [])]

    @staticmethod
    def _graph(params, found, model, good, gain, readnoise):
        from ..core import graph
        from .imutil import _plot

        g = graph.Graph([f"Noise characteristics of image {params.input}",
                         f"Read noise = {readnoise:g} e-, Gain = {gain:g} e-/DN"],
                        "Data value", "Sigma")
        half = (found.value[1] - found.value[0]) / 4 if found.value.size > 1 else 1.0
        for v, s, e in zip(found.value[good], found.sigma[good], found.error[good],
                           strict=True):
            g.line([v - half, v + half], [s, s])
            g.line([v, v], [s - e, s + e])
        g.line(found.value, model, color=2)
        return _plot(g, params.device, "apnoise", Path(params.input).stem + ".noise.svg",
                     task="apnoise")
