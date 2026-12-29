"""imred.specred's fibre tasks: skysub, the sky fibres' mean taken off the others, and
msresp1d, how much light each fibre lets through.

Both are scripts in IRAF, over scombine, sarith, apall, fit1d and bscale; here they are the
same over harwood's, which are checked against IRAF one by one."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult
from .irred import _target

WHY = {
    "choose": "The fibres that were on empty sky: they saw the same sky as the others, at "
              "the same moment.",
    "edit": "A fibre meant for the sky may have a star in it. Its spectrum stands out from "
            "the others: d takes it away, q goes on with those left.",
    "sky": "The mean of many sky fibres has less noise than any of them, and the rejection "
           "leaves out a cosmic ray, or a star, that only one has.",
    "subtract": "The sky is resampled onto each spectrum's wavelengths before it is taken "
                "off.",
    "extract": "Each fibre's light summed across its width, in the apertures of the "
               "reference: the response has to be measured in the pixels the objects are.",
    "fit": "The mean of all the fibres is fitted, and each is divided by that fit: the "
           "lamp's own colours go, and what differs from fibre to fibre stays.",
    "image": "The twilight sky lights every fibre alike, which a lamp in the dome does not: "
             "the level of each fibre comes from it, and the detail from the flat.",
    "file": "Each fibre brought to a level of 1, and multiplied by its throughput in the "
            "file.",
    "normalize": "The whole response divided by its mean: dividing by it leaves the counts of "
                 "a typical fibre as they were.",
}


def _spectra(name: str):
    """A spectrum file's path, header and apertures."""
    from .onedtools import _read

    try:
        return _read(name)
    except FileNotFoundError:
        advice.fail(f"{name} not found", "check the name", FileNotFoundError)


def _beam(aperture) -> int:
    return aperture.number if aperture.beam is None else aperture.beam


# ----------------------------------------------------------------- skysub

class SkysubParams(TaskParams):
    input: str = Field(..., description="Spectra of a fibre frame, one file each. Commas, "
                                        "globs and @lists expand.",
                       json_schema_extra={"positional": True})
    output: str = Field("", description="The spectra without the sky, one file for each "
                                        "input. Empty: written over the input.")
    objaps: str = Field("", description="Apertures to write (1,3-5). Empty: all, with the sky "
                                        "fibres themselves.")
    skyaps: str = Field("", description="Apertures on the sky.")
    objbeams: str = Field("", description="Beams to write.")
    skybeams: str = Field("", description="Beams on the sky: 0, as fibre positioners number "
                                          "them.")
    skyedit: bool = Field(False, description="See the sky spectra together first, and take "
                                             "away the bad ones, in the specplot window.")
    combine: Literal["average", "median", "sum"] = Field(
        "average", description="How the sky spectra are combined.")
    reject: Literal["none", "minmax", "avsigclip"] = Field(
        "avsigclip", description="What is left out at each wavelength: nothing, the highest "
                                 "and the lowest, or what is too far from the median.")
    scale: Literal["none", "mode", "median", "mean"] = Field(
        "none", description="Bring the sky spectra to the same level first, by this.")
    saveskys: bool = Field(True, description="Keep the sky, as sky<output>.")
    logfile: str = Field("STDOUT", description="The log: STDOUT, a file it is added to, or "
                                               "empty for none.")
    gcommands: str = Field("", description="With --skyedit: specplot's keys from a file, "
                                           "instead of the window.")


def _master(params, name: str, wanted: list[int], path: Path, shown: str) -> list[str]:
    """The sky of these apertures, into path; the log with the name shown."""
    from .onedtools import Scombine, ScombineParams

    result = Scombine().execute(ScombineParams(
        input=name, output=str(path), apertures=",".join(map(str, wanted)), group="all",
        combine=params.combine, reject=params.reject, first=True, scale=params.scale,
        lsigma=3.0, hsigma=2.0, sigscale=0.0))
    return [line.replace(str(path.with_suffix("")), shown) for line in result.data["text"]]


def _sky_band(before, after) -> None:
    """The background band is what was taken off: the sky is added to it. IRAF subtracts it."""
    for old, new in zip(before, after, strict=True):
        if new.sky is not None and old.sky is not None:
            new.sky = 2.0 * old.sky - new.sky


@register
class Skysub(Task[SkysubParams]):
    """IRAF's skysub, from noao/imred/src/fibers/skysub.cl. Checked pixel for pixel against
    IRAF 2.18."""

    name = "skysub"
    package = "specred"
    description = "Subtract the sky fibres' mean from the spectra of the other fibres."
    Params = SkysubParams

    def plan(self, params: SkysubParams) -> list[Step]:
        chosen = [f"{word} {text}" for word, text in (("apertures", params.skyaps),
                                                      ("beams", params.skybeams)) if text]
        return [Step("choose", " and ".join(chosen) or "every spectrum", why=WHY["choose"]),
                *([Step("edit", params.gcommands or "in the window", why=WHY["edit"])]
                  if params.skyedit else []),
                Step("sky", f"{params.combine}, reject {params.reject}, scale {params.scale}",
                     why=WHY["sky"]),
                Step("subtract", params.input, why=WHY["subtract"]),
                Step("write", params.output or "over the input")]

    def _edited(self, params, name: str, wanted: list[int]) -> list[int]:
        """The sky apertures left after specplot."""
        from ..core import specplot, splot
        from .specplot import SpecplotParams

        plot = SpecplotParams(spectra=[name], apertures=",".join(map(str, wanted)),
                              autolayout=False, yscale=True,
                              title=f"Edit sky spectra from {name}")
        values = plot.model_dump() | {"nsum": (1, 1)}
        if params.gcommands:
            session = specplot.Specplot(values, iter([]))
            session.run([name], splot.cursor_reads(
                Path(params.gcommands).read_text(encoding="utf-8")))
        else:
            from ..viewer import specplot_panel

            panel = specplot_panel.run(values, [name])
            session = panel.session
            if panel.error is not None:
                advice.fail(f"specplot stopped: {panel.error}", "see the message above")
        return sorted({int(sp.sh.ap) for sp in session.sps})

    def execute(self, params: SkysubParams) -> TaskResult:
        from ..core import images, ranges, spectrum
        from .onedtools import Sarith, SarithParams

        names = [str(s) for s in images.expand(params.input)]
        outs = [o.strip() for o in images.split_list(params.output) if o.strip()]
        if outs and len(outs) != len(names):
            advice.fail(f"{len(names)} inputs and {len(outs)} outputs",
                        "give one output for each input, or none to write over the inputs")
        top = ranges.RNG_MAXINT
        try:
            aps, beams = (ranges.parse(t, -top, top) for t in (params.skyaps, params.skybeams))
        except ValueError:
            advice.fail("Bad aperture or beam list", "write it as 1,3-5.")
        inputs = {Path(_spectra(name)[0]).resolve() for name in names}
        steps = self.plan(params)
        by_action = {step.action: step for step in steps}
        text, written, warnings = [], [], []
        if not params.skyaps.strip() and not params.skybeams.strip():
            warnings.append(advice.warn(
                "No sky fibres were given: the mean of every spectrum is taken off",
                "say which are on the sky, with --skyaps or --skybeams"))
        for k, name in enumerate(names):
            path, _, apertures = _spectra(name)
            target = _target(outs[k]) if outs else Path(path)
            shown = "sky" + target.name.removesuffix(".fits").removesuffix(".ms")
            keep = target.with_name(shown + ".fits")
            if params.saveskys and keep.resolve() in inputs | {target.resolve()}:
                advice.fail(f"The sky would be written over {keep}",
                            "give another --output, or --no-saveskys")
            wanted = [a.number for a in apertures if a.number in aps and _beam(a) in beams]
            if wanted and params.skyedit:
                wanted = self._edited(params, name, wanted)
                by_action["edit"].measured = {"left": ", ".join(map(str, wanted))}
            if not wanted:
                advice.fail(f"{name}: no sky spectra", "check --skyaps and --skybeams; slist "
                                                       "shows the apertures and beams")
            by_action["sky"].measured = {"spectra": len(wanted)}
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as folder:
                sky, out = Path(folder) / (shown + ".fits"), Path(folder) / target.name
                text += _master(params, name, wanted, sky, shown)
                result = Sarith().execute(SarithParams(
                    input1=name, op="-", input2=str(sky), output=str(out),
                    apertures=params.objaps, beams=params.objbeams, ignoreaps=True,
                    verbose=True))
                if not result.outputs:
                    advice.fail(f"{name}: no object spectra", "check --objaps and --objbeams")
                text += [line.replace(str(sky.with_suffix("")), shown)
                         .replace(str(out).removesuffix(".fits"),
                                  target.name.removesuffix(".fits"))
                         for line in result.data["text"]]
                made = spectrum.read(out)
                if any(a.sky is not None for a in made):
                    from astropy.io import fits

                    kept = {a.number: a for a in apertures}
                    _sky_band([kept[a.number] for a in made], made)
                    spectrum.write(out, made, header=fits.getheader(out), source=name)
                if params.saveskys:
                    os.replace(sky, keep)
                os.replace(out, target)
            written += [target, *([keep] if params.saveskys else [])]
        log = params.logfile.strip()
        if log and log != "STDOUT":
            with open(log, "a", encoding="utf-8") as handle:
                handle.write("".join(line + "\n" for line in text))
        return TaskResult(outputs=written, steps=steps, warnings=warnings,
                          data={"text": text} if log == "STDOUT" else {},
                          history=[f"skysub: {len(names)} file(s)"])


# ----------------------------------------------------------------- msresp1d

class Msresp1dParams(TaskParams):
    flat: str = Field(..., description="The lamp through the fibres: a frame, extracted here, "
                                       "or its spectra. \"\" for none.",
                      json_schema_extra={"positional": True})
    throughput: str = Field("", description="What lit every fibre alike, such as the twilight "
                                            "sky (a frame or its spectra), or a text file "
                                            "with an aperture and its throughput on each "
                                            "line.")
    apreference: str = Field("", description="The frame whose apertures are used. Empty: the "
                                             "flat's own.")
    response: str = Field(..., description="The response, a spectrum for each aperture.",
                          json_schema_extra={"positional": True})
    recenter: bool = Field(False, description="Recenter the reference's apertures?")
    edit: bool = Field(False, description="Look at the apertures and change them, in the "
                                          "apedit window?")
    trace: bool = Field(False, description="Trace the spectra again?")
    clean: bool = Field(False, description="Detect and replace bad pixels?")
    fitflat: bool = Field(False, description="Divide the flat by a fit to its mean spectrum: "
                                             "the lamp's colours go. IRAF's dofibers does.")
    interactive: bool = Field(False, description="Fit it by hand, in the icfit window?")
    function: Literal["spline3", "legendre", "chebyshev", "spline1"] = Field(
        "spline3", description="The fitting function.")
    order: int = Field(20, ge=1, description="Its order: polynomial terms, or spline pieces.")
    cursor: str = Field("", description="The fit's keys from a file, instead of the window.")
    database: Path = Field(Path("."), description="Reduction directory holding database/.")


def _operate(op: str, apertures, others, by_line: bool = False):
    """sarith on each aperture's flux: with a number, or with the aperture of the same number,
    resampled onto it (by_line: the one on the same line, or the last)."""
    from ..core import sarith

    out = []
    for i, aperture in enumerate(apertures):
        sh = sarith.open_aperture(aperture, "", "", "flux")
        sarith.extract(sh, None, None, True, "poly5")
        if isinstance(others, float):
            out.append(sarith.arith(op, sh, None, others, False, 0.0))
            continue
        other = others[min(i, len(others) - 1)] if by_line else \
            next(o for o in others if o.number == aperture.number)
        second = sarith.open_aperture(other, "", "", "flux")
        sarith.rebin(second, sh, "poly5")
        out.append(sarith.arith(op, sh, second, None, False, 0.0))
    for aperture, data in zip(apertures, out, strict=True):
        aperture.flux = data.astype(float)


def _levels(apertures, kind: str = "fit") -> None:
    """fit1d with a legendre of order 1, a constant: each aperture's level, or it over it."""
    import numpy as np

    from ..core import fit1d

    spec = dict(sample="*", naverage=1, order=1, low_reject=0.0, high_reject=0.0, niterate=0,
                grow=0.0, function="legendre")
    for aperture in apertures:
        values, _ = fit1d.fit1d(np.asarray(aperture.flux, np.float32)[None], 1, kind, spec)
        aperture.flux = values[0].astype(float)


def _throughputs(path: str) -> list[tuple[int, float]]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        words = line.split("#")[0].split()
        try:
            out.append((int(words[0]), float(words[1])))
        except (IndexError, ValueError):
            if words:
                advice.fail(f"{path}: not an aperture and a throughput: {line.strip()}",
                            "write a number and a value on each line")
    if not out:
        advice.fail(f"{path} has no throughputs", "write an aperture and a value on each line")
    return out


@register
class Msresp1d(Task[Msresp1dParams]):
    """IRAF's msresp1d, from noao/imred/specred/msresp1d.cl. Checked pixel for pixel against
    IRAF 2.18."""

    name = "msresp1d"
    package = "specred"
    description = "Make the response of each fibre, from a flat, the twilight sky or a file."
    Params = Msresp1dParams

    def plan(self, params: Msresp1dParams) -> list[Step]:
        names = [n for n in (params.flat, params.throughput) if n]
        steps = [Step("extract", " and ".join(names), why=WHY["extract"])]
        if params.flat and params.fitflat:
            steps.append(Step("fit", f"{params.function} order {params.order}",
                              why=WHY["fit"]))
        if params.throughput:
            what = "image" if self._image(params.throughput) else "file"
            steps.append(Step("throughput", f"{what} {params.throughput}", why=WHY[what]))
        return [*steps, Step("normalize", "to a mean of 1", why=WHY["normalize"]),
                Step("write", params.response)]

    @staticmethod
    def _image(name: str) -> bool:
        from ..core import images

        path = Path(images.parse(name).path)
        path = path if path.exists() else Path(f"{path}.fits")
        if not path.exists():
            advice.fail(f"Throughput file or image not found - {name}", "check the name",
                        FileNotFoundError)
        with open(path, "rb") as handle:
            start = handle.read(9)
        return start.startswith((b"SIMPLE  =", b"\x1f\x8b"))

    def _extracted(self, params, name: str, reference: str, text: list, said: str = ""):
        """The spectra of a file: as they are, or extracted from a frame with the reference's
        apertures and the project's settings for apall."""
        from astropy.io import fits

        from ..core import params as settings
        from ..core import spectrum
        from .apextract import ApAll, ApAllParams

        path = Path(name) if Path(name).exists() else Path(f"{name}.fits")
        if not path.exists():
            advice.fail(f"{name} not found", "check the name", FileNotFoundError)
        with fits.open(path, memmap=False) as hdul:
            header = hdul[0].header.copy()
            if any(h.header.get("EXTNAME", "").upper() == spectrum.EXTNAME for h in hdul):
                return header, spectrum.read(path)
        if said:
            text.append(f"{said} {name}")
        own = not reference or \
            Path(reference).name.removesuffix(".fits") == path.name.removesuffix(".fits")
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "o.fits"
            values = settings.values(settings.resolve("apall", ApAllParams, dict(
                input=str(path), output=str(target), references="" if own else reference,
                find=True, recenter=params.recenter and not own, resize=False,
                edit=params.edit, trace=params.trace and not own, extract=True,
                background="none", clean=params.clean, format="harwood", nsubaps=1,
                database=params.database)))
            ApAll().execute(ApAllParams(**values))
            return fits.getheader(target), spectrum.read(target)

    def execute(self, params: Msresp1dParams) -> TaskResult:
        import numpy as np

        from ..core import bscale, fit1d, iraffmt, spectrum

        flat, through = params.flat.strip(), params.throughput.strip()
        target = _target(params.response, "response")
        if target.resolve() in {Path(f"{n.removesuffix('.fits')}.fits").resolve()
                                for n in (flat, through) if n}:
            advice.fail("Bad response image name", "it is one of the inputs: give another")
        if not flat and not through:
            advice.fail("No flat field or throughput specified",
                        "give a flat, --throughput or both")
        reference = params.apreference.strip() or flat
        steps = self.plan(params)
        by_action = {step.action: step for step in steps}
        image = bool(through) and self._image(through)
        if not reference and not image:
            advice.fail("Aperture reference image required", "give --apreference")
        text, warnings = [], []
        header = None
        if flat:
            header, resp = self._extracted(params, flat, reference, text, "Extract flat field")
            if params.fitflat:
                text.append(f"Fit and ratio flat field {flat}")
                if len({np.size(a.flux) for a in resp}) > 1:
                    advice.fail(f"{flat}: the spectra have different lengths",
                                "give the frame, or spectra as apall writes them")
                mean = np.zeros(np.size(resp[0].flux), np.float32)
                for aperture in resp:
                    mean = mean + np.asarray(aperture.flux, np.float32)
                mean = mean / np.float32(len(resp))
                spec = dict(sample="*", naverage=1, order=params.order, low_reject=0.0,
                            high_reject=0.0, niterate=1, grow=0.0, function=params.function)
                if params.interactive or params.cursor:
                    from .longslit import _by_hand, _forget

                    _forget(params.cursor)
                    spec, _ = _by_hand(params, np.arange(1, mean.size + 1, dtype=np.float32),
                                       mean, spec, f"{flat}: mean of the fibres", "Column")
                values, said = fit1d.fit1d(mean[None], 1, "fit", spec)
                text += said
                first = resp[0]
                lamp = spectrum.Aperture(first.number, first.centre, first.low, first.high,
                                         pixel=first.pixel, flux=values[0].astype(float),
                                         wavelength=first.wavelength, redshift=first.redshift)
                _operate("/", resp, [lamp], by_line=True)
        if image:
            sky_header, sky = self._extracted(params, through, reference, text,
                                              "Extract throughput image")
            if flat:
                text.append("Correct flat field to throughput image")
                missing = {a.number for a in resp} ^ {a.number for a in sky}
                if missing:
                    advice.fail(f"{flat} and {through} do not have the same apertures: "
                                f"{', '.join(map(str, sorted(missing)))}",
                                "extract both with the same --apreference")
                _operate("/", sky, resp)
                _levels(sky)
                _operate("*", resp, sky)
            else:
                text.append("Compute aperture throughput from image")
                header, resp = sky_header, sky
                _levels(resp)
        elif through:
            given = _throughputs(through)
            if flat:
                text.append(f"Correct flat field with throughput file {through}")
                _levels(resp, "ratio")
            else:
                text.append(f"Set aperture throughput using {through}")
                header, resp = self._extracted(params, reference, reference, text)
                _operate("replace", resp, 0.0)
            numbers = {a.number for a in resp}
            for number, value in given:
                _operate("*" if flat else "replace",
                         [a for a in resp if a.number == number], value)
            for number in sorted({n for n, _ in given} - numbers):
                warnings.append(advice.warn(f"{through}: there is no aperture {number}",
                                            "check the file against slist"))
            left = sorted(numbers - {n for n, _ in given})
            if left:
                warnings.append(advice.problem(
                    f"{through} has no throughput for aperture(s) "
                    f"{', '.join(map(str, left))}: {'1' if flat else '0'} was used",
                    "add them to the file, one on each line"))
        text.append(f"Create the normalized response {params.response}")
        data = np.array([np.asarray(a.flux, np.float32) for a in resp])
        stats = bscale.statistics(data, "", 1)
        if stats.mean == 0:
            advice.fail("The response is 0 everywhere", "check the flat and the throughputs")
        data = bscale.scale(data, 0.0, stats.mean)
        text.append("Average aperture response:")
        rows = []
        for aperture, values in zip(resp, data, strict=True):
            total = np.float32(0)
            for value in values:
                total = np.float32(total + value)
            level = np.float32(total / np.float32(values.size))
            rows.append({"aperture": aperture.number, "response": float(level)})
            text.append(f"{aperture.number}.  {iraffmt.g(float(level))}")
            aperture.flux = values.astype(float)
            aperture.error = aperture.raw = aperture.sky = None
        by_action["normalize"].measured = {"mean before": float(f"{stats.mean:.7g}")}
        spectrum.write(target, resp, header=header, source=flat or through)
        return TaskResult(outputs=[target], steps=steps, warnings=warnings,
                          data={"text": text, "rows": rows},
                          history=[f"msresp1d: {len(resp)} apertures, divided by "
                                   f"{stats.mean:.7g}"])
