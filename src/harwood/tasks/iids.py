"""iids -- the spectra of the IIDS and the IRS, and any others kept one to a file.

Kitt Peak's scanners had two apertures, one on the object and one on the sky, and wrote a
file for each at every exposure: root.0001, root.0002... These tasks take a root and the
numbers of the records, and do what is done to such spectra: correct the counts the detector
missed, divide by a flat, take the sky seen by the same aperture from the object, add.

From iraf-community 2.18: noao/onedspec/irsiids. See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field

from ..core import advice, cursorfile, iraffmt
from ..core import idsrecords as ids
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult, format_field

_POSITIONAL = {"positional": True}
f32 = np.float32

WHY = {
    "records": "One spectrum to a file, named by a root and a number of four figures: n and "
               "1-4 are n.0001 to n.0004. The numbers are taken in the order they are given.",
    "missed": "While the detector deals with one photon it does not see the next, so the "
              "brighter the light the more counts are missing. The correction is worked out "
              "from the rate, counts over exposure, and has to come before anything that "
              "changes the counts.",
    "flat": "What is left of a lamp's spectrum once its smooth shape is divided out is how "
            "the sensitivity goes from one pixel to the next.",
    "beam": "Each aperture has its own response, so the sky to take from an object is the one "
            "the same aperture saw, before or after: the telescope is moved to put the "
            "object now in one, now in the other.",
    "rates": "They are divided by their exposures first, taken from each other as rates, and "
             "given back the exposure of the objects all together, so that the counts still "
             "say how much noise there is.",
}


class _Input(TaskParams):
    input: str = Field(..., description="Root name of the spectra: n for n.0001, n.0002. With "
                                        "no records, a template of images.")
    records: str = Field(..., description="Record numbers: 1-4,7 or 10-20x2, taken in the "
                                          "order given. Empty (\"\"), the input is a "
                                          "template.")


class _InOut(_Input):
    output: str = Field(..., description="Root name of the new spectra.")
    start_rec: int = Field(1, ge=0, le=9999, description="Number of the first new spectrum.",
                           json_schema_extra=_POSITIONAL)


class _Written(TaskParams):
    clobber: bool = Field(False, description="Write over spectra that are already there.")
    format: Literal["harwood", "iraf"] = format_field()


class _Dead(TaskParams):
    ccmode: Literal["photo", "iids"] = Field(
        "iids", description="How the missed counts are put back: iids, the scanner's dead "
                            "time "
                            "and then a power law; photo, a photometer's, x exp(x "
                            "t/exposure).")
    deadtime: float = Field(1.424e-3, gt=0, description="The detector's dead time, in "
                                                        "seconds.")
    power: float = Field(0.975, gt=0, description="Exponent of the power law of the iids "
                                                  "mode; "
                                                  "1 leaves it out.")


# ------------------------------------------------------------------ files

class _Run:
    """What a task says and writes."""

    def __init__(self, params) -> None:
        self.params, self.said, self.warnings, self.outputs = params, [], [], []
        self.rec = getattr(params, "start_rec", 1)

    def say(self, text: str) -> None:
        self.said.append(text)

    def open(self, name: str):
        """The record, or None with IRAF's warning."""
        try:
            return ids.read(name)
        except (OSError, ValueError) as error:
            self.say(f"Warning: Cannot open image ({name})")
            why = "" if isinstance(error, FileNotFoundError) else \
                f": {str(error).splitlines()[0]}"
            self.warnings.append(advice.warn(
                f"{name} could not be opened, and was left out{why}",
                "check the root and the numbers; 'harwood slist1d' lists what there is."))
            return None

    def names(self) -> list[str]:
        return ids.names(self.params.input, self.params.records)

    def one_line(self, record) -> None:
        if record.data.shape[0] > 1:
            self.warnings.append(advice.warn(
                f"{record.name} has {record.data.shape[0]} spectra and only the first was "
                "used",
                "write one spectrum to a file, with scopy, to have the others too."))

    def together(self, records) -> int:
        """The pixels a group has in common, and whether they are the same wavelengths."""
        sizes = {r.y.size for r in records}
        if len(sizes) > 1:
            self.warnings.append(advice.warn(
                f"{records[0].name} and those with it are not of one length "
                f"({min(sizes)} to {max(sizes)} pixels): only what they all have was kept",
                "check that they are of the same instrument and setting."))
        grids = {tuple(ids.real(r.header, k) for k in ("CRVAL1", "CDELT1", "CRPIX1"))
                 for r in records if r.apertures is None and "CRVAL1" in r.header}
        if len(grids) > 1:
            self.warnings.append(advice.problem(
                f"{records[0].name} and those with it do not start at one wavelength with one "
                "step, and they are put together pixel by pixel",
                "put them on one grid first, with dispcor, or use scombine, which takes the "
                "wavelengths into account."))
        return min(sizes)

    def target(self, root: str, number: int, own: Path | None = None) -> Path:
        path = Path(f"{root}.{number:04d}.fits")
        if path.exists() and not self.params.clobber and \
                not (own is not None and path.resolve() == own.resolve()):
            advice.fail(f"{path} is already there",
                        "give another root, another --start-rec, or --clobber to write "
                        "over it.", FileExistsError)
        return path

    def write(self, path: Path, like, y, header, var=None, dq=None, note: str = "") -> None:
        """The pixels in the file of the kind they came in."""
        from ..core import mef, provenance, spectrum

        provenance.stamp_header(header, [f"{self.name}: {note}"] if note else None)
        path.parent.mkdir(parents=True, exist_ok=True)
        y = np.atleast_2d(np.asarray(y, f32))
        if like.apertures is not None:
            from dataclasses import replace

            n = y.shape[1]
            cut = {c: getattr(like.apertures[0], c)[:n] for c in ("pixel", "wavelength")
                   if getattr(like.apertures[0], c) is not None}
            aperture = replace(
                like.apertures[0], flux=y[0].astype(float), sky=None, raw=None, title=str(
                    header.get("OBJECT", "")), dq=None if dq is None else np.ravel(dq),
                error=None if var is None else np.sqrt(np.ravel(var)), **cut)
            spectrum.write(path, [aperture], header=header)
        else:
            shape = y if y.shape[0] > 1 else y[0]
            for key in ("BSCALE", "BZERO"):
                header.remove(key, ignore_missing=True)
            mef.save(path, shape, header,
                     None if var is None else np.reshape(var, shape.shape),
                     None if dq is None else np.reshape(dq, shape.shape),
                     format="iraf" if var is None and dq is None else self.params.format,
                     keep_type=True)
        self.outputs.append(path)

    def result(self, steps, history: str = "", **data) -> TaskResult:
        if hasattr(self.params, "start_rec"):
            data["next record"] = self.rec
        return TaskResult(outputs=self.outputs, steps=steps, warnings=self.warnings,
                          data={"text": self.said, **data},
                          history=[history] if history else [])


def _run(task, params) -> _Run:
    run = _Run(params)
    run.name = task.name
    return run


def _sum(records, size: int, weights=None):
    """The records added pixel by pixel, each times its weight, with their variance."""
    weights = [f32(1)] * len(records) if weights is None else weights
    total = np.zeros(size, f32)
    for record, weight in zip(records, weights, strict=True):
        total = record.y[:size] * f32(weight) + total
    var = None
    if all(r.var is not None for r in records):
        var = sum(r.var[0][:size] * float(w) ** 2
                  for r, w in zip(records, weights, strict=True))
    return total, var, _bad(records, size)


def _bad(records, size: int):
    bad = None
    for record in records:
        if record.dq is not None:
            bad = record.dq[0][:size] if bad is None else bad | record.dq[0][:size]
    return bad


def _exposures(records) -> f32:
    total = f32(0)
    for record in records:
        total = f32(total + record.exposure)
    return total


# ---------------------------------------------------------- adding, taking

class AddsetsParams(_InOut, _Written):
    subset: int = Field(2, ge=1, description="How many spectra, one after the other, make "
                                             "each new one.")
    weighting: bool = Field(True, description="Weigh spectra in flux by their exposures. "
                                              "Counts are added as they are.")


@register
class Addsets(Task[AddsetsParams]):
    name = "addsets"
    package = "iids"
    description = "Add a string of spectra a few at a time."
    Params = AddsetsParams

    def plan(self, params: AddsetsParams) -> list[Step]:
        return [Step("read", f"{params.input} {params.records}", why=WHY["records"]),
                Step("add", f"every {params.subset}",
                     why="Counts add up, and so do their exposures. A flux is the same "
                         "however "
                         "long it was looked at, so spectra in flux (CA-FLAG 0) are averaged, "
                         "the longer exposures weighing more."),
                Step("write", f"{params.output}.{params.start_rec:04d} and on",
                     why="With the header of the last spectrum of each group and the exposure "
                         "of them all.")]

    def execute(self, params: AddsetsParams) -> TaskResult:
        run, group = _run(self, params), []
        for name in run.names():
            record = run.open(name)
            if record is None:
                continue
            run.one_line(record)
            run.say(f"[{name}] added")
            group.append(record)
            if len(group) == params.subset:
                self._write(run, group)
                group = []
        if group:
            missing = params.subset - len(group)
            self._write(run, group)
            run.say(f"Unfulfilled subset accumulation written - missing {missing} spectra")
            run.warnings.append(advice.warn(
                f"the last spectrum was made of {len(group)}, not {params.subset}: there were "
                "no more records", "check the record numbers, or --subset, if that is not "
                                   "what "
                                   "you meant."))
        return run.result(self.plan(params), f"addsets {params.input} {params.records} by "
                                             f"{params.subset}")

    @staticmethod
    def _write(run: _Run, group) -> None:
        params, last = run.params, group[-1]
        size = run.together(group)
        flags = {r.flag("CA-FLAG") == 0 for r in group}
        if len(flags) > 1:
            advice.fail(f"{group[0].name} to {last.name}: some are in flux and some in counts",
                        "calibrate them all, or none, before they are added.")
        flux = flags.pop()
        weights = [r.exposure if flux and params.weighting else f32(1) for r in group]
        total, var, bad = _sum(group, size, weights)
        if flux:
            scale = f32(0)
            for weight in weights:
                scale = f32(scale + weight)
            if scale <= 0:
                advice.fail(f"{group[0].name} to {last.name} have no exposure to be weighed "
                            "by",
                            "correct EXPOSURE with hedit, or give --no-weighting.")
            total = total / scale
            var = None if var is None else var / float(scale) ** 2
        header = last.header.copy()
        ids.set_exposure(header, _exposures(group), "EXPOSURE")
        path = run.target(params.output, run.rec)
        run.say(f"writing [{params.output}.{run.rec:04d}]: {last.title}")
        run.write(path, last, total, header, var, bad,
                  f"{'mean' if flux else 'sum'} of {', '.join(r.name for r in group)}")
        run.rec += 1


class SubsetsParams(_InOut, _Written):
    pass


@register
class Subsets(Task[SubsetsParams]):
    name = "subsets"
    package = "iids"
    description = "Subtract the second spectrum of each pair from the first."
    Params = SubsetsParams

    def plan(self, params: SubsetsParams) -> list[Step]:
        return [Step("read", f"{params.input} {params.records}", why=WHY["records"]),
                Step("subtract", "the second of each pair from the first",
                     why="Pixel by pixel, as they are: the exposures are not taken into "
                         "account, so the two should be of one."),
                Step("write", f"{params.output}.{params.start_rec:04d} and on",
                     why="With the header of the first.")]

    def execute(self, params: SubsetsParams) -> TaskResult:
        run, first = _run(self, params), None
        for name in run.names():
            record = run.open(name)
            if record is None:
                continue
            run.one_line(record)
            if first is None:
                first = record
                run.say(f"[{name}] added")
                continue
            run.say(f"[{name}] subtracted")
            size = run.together([first, record])
            if first.exposure != record.exposure:
                run.warnings.append(advice.warn(
                    f"{first.name} has {first.exposure:g} s and {name} {record.exposure:g} s, "
                    "and they were subtracted as they are",
                    "divide each by its exposure first, or use bswitch, which works in "
                    "counts per second."))
            y = first.y[:size] - record.y[:size]
            var = None if first.var is None or record.var is None else \
                first.var[0][:size] + record.var[0][:size]
            header = first.header.copy()
            ids.set_exposure(header, first.exposure, "EXPOSURE")
            path = run.target(params.output, run.rec)
            run.say(f"writing [{params.output}.{run.rec:04d}]: {first.title}")
            run.write(path, first, y, header, var, _bad([first, record], size),
                      f"{first.name} - {name}")
            run.rec += 1
            first = None
        if first is not None:
            run.say("Unfulfilled pair ignored")
            run.warnings.append(advice.warn(
                f"{first.name} was left without its pair, and nothing was written for it",
                "give an even number of records, the one to subtract after each."))
        return run.result(self.plan(params), f"subsets {params.input} {params.records}")


class SumsParams(_InOut, _Written):
    pass


@register
class Sums(Task[SumsParams]):
    name = "sums"
    package = "iids"
    description = "Add up the objects and the skies of each aperture."
    Params = SumsParams

    def plan(self, params: SumsParams) -> list[Step]:
        return [Step("read", f"{params.input} {params.records}", why=WHY["records"]),
                Step("add", "by aperture (BEAM-NUM), object and sky apart (OFLAG)",
                     why="Two sums for each aperture, four for the IIDS: what each saw of the "
                         "object and what it saw of the sky."),
                Step("write", f"{params.output}.{params.start_rec:04d} and on",
                     why="The aperture's sky, then its objects, then the next aperture.")]

    def execute(self, params: SumsParams) -> TaskResult:
        run, groups = _run(self, params), {}
        run.say("Accumulating spectra --")
        for name in run.names():
            record = run.open(name)
            if record is None:
                continue
            run.one_line(record)
            beam = _beam(record)
            kind = "object" if record.is_object else "sky   "
            run.say(f"[{name}] {kind} spectrum added to aperture {beam}")
            groups.setdefault((beam, record.is_object), []).append(record)
        for (beam, is_object), group in sorted(groups.items()):
            total, var, bad = _sum(group, run.together(group))
            header = group[-1].header.copy()
            header["OBJECT"] = f"Summation:{group[0].title}"
            ids.set_exposure(header, _exposures(group), "EXPOSURE")
            path = run.target(params.output, run.rec)
            run.write(path, group[-1], total, header, var, bad,
                      f"sum of {', '.join(r.name for r in group)}")
            run.say(f"{'Object' if is_object else 'Sky   '} sum for aperture {beam} --> "
                    f"[{params.output}.{run.rec:04d}]")
            run.rec += 1
        return run.result(self.plan(params), f"sums {params.input} {params.records}")


def _beam(record) -> int:
    beam = record.beam
    if not 0 <= beam < ids.MAX_BEAMS:
        advice.fail(f"{record.name}: Invalid aperture number ({beam})",
                    f"BEAM-NUM goes from 0 to {ids.MAX_BEAMS - 1}; correct it with hedit.")
    return beam


# ------------------------------------------------------- the counts missed

def _corrected(run: _Run, record, params, y, var, expo):
    """The coincidence correction as it still is to be done: the counts, the variance and
    the CO-FLAG, None when there was nothing to do."""
    coflag = record.flag("CO-FLAG")
    if coflag > 0:
        return y, var, None
    if expo <= 0:
        run.warnings.append(advice.problem(
            f"{record.name} has an exposure of {expo:g} s, and the counts missed cannot be "
            "worked out without one", "correct EXPOSURE with hedit and do it again."))
        return y, var, None
    if coflag == 0 and params.ccmode == "photo":
        run.warnings.append(advice.warn(
            f"{record.name} already had the scanner's dead time corrected (CO-FLAG 0), and "
            "has the photometer's now on top of it",
            "use --ccmode iids, which goes on from where it was, unless you mean both."))
    if "EXPOSURE" not in record.header and "ITIME" not in record.header and \
            "EXPTIME" not in record.header:
        run.warnings.append(advice.problem(
            f"{record.name} does not say its exposure, and 1 s was taken: the counts missed "
            "come from the rate, and will be wrong",
            "put EXPOSURE in the header with hedit and do it again."))
    args = (expo, coflag, params.deadtime, params.power, params.ccmode)
    out, flag = ids.coincor(y, *args)
    if var is not None:
        var = var * ids.coincor_slope(y, *args) ** 2
    if params.ccmode == "iids" and coflag == -1:
        full = int(np.sum(y / f32(expo) * f32(params.deadtime) >= 1))
        if full:
            run.warnings.append(advice.problem(
                f"{record.name}: {full} pixels have more counts than the dead time lets "
                "through, and were left without the dead time's correction",
                "check --deadtime and the exposure; such pixels are saturated."))
    return out, var, flag


class CoincorParams(_Input, _Dead, _Written):
    output: str = Field("", description="Root name of the corrected spectra. Left out, with "
                                        "--inplace, they are corrected where they are.",
                        json_schema_extra=_POSITIONAL)
    start_rec: int = Field(1, ge=0, le=9999, description="Number of the first new spectrum.",
                           json_schema_extra=_POSITIONAL)
    inplace: bool = Field(False, description="With no output, write over the spectra "
                                             "themselves, as IRAF does.")


@register
class Coincor(Task[CoincorParams]):
    name = "coincor"
    package = "iids"
    description = "Correct spectra for the counts missed in the detector's dead time."
    Params = CoincorParams

    def plan(self, params: CoincorParams) -> list[Step]:
        how = (f"iids: dead time {params.deadtime:g} s, power {params.power:g}"
               if params.ccmode == "iids" else f"photo: dead time {params.deadtime:g} s")
        where = f"{params.output}.{params.start_rec:04d} and on" if params.output else \
            "the spectra themselves"
        return [Step("read", f"{params.input} {params.records}", why=WHY["records"]),
                Step("correct", how, why=WHY["missed"]),
                Step("write", where, why="With CO-FLAG saying which correction was done, so "
                                         "that it is not done twice.")]

    def execute(self, params: CoincorParams) -> TaskResult:
        if not params.output and not params.inplace:
            advice.fail("no output root was given",
                        "give one after the records, or --inplace to correct the spectra "
                        "where "
                        "they are.")
        run = _run(self, params)
        for name in run.names():
            record = run.open(name)
            if record is None:
                run.rec += 1
                continue
            if record.flag("CO-FLAG") > 0:
                run.say(f"[{record.path.name}] already coincidence corrected")
                continue
            path = record.path
            if params.output:
                path = run.target(params.output, run.rec)
                run.rec += 1
            lines, variances, flag = [], [], None
            for i, y in enumerate(record.data):
                y, var, flag = _corrected(run, record, params, y,
                                          None if record.var is None else record.var[i],
                                          record.exposure)
                lines.append(y)
                variances.append(var)
            header = record.header.copy()
            if flag is not None:
                header["CO-FLAG"] = flag
            run.write(path, record, np.array(lines), header,
                      None if record.var is None else np.array(variances), record.dq,
                      f"{params.ccmode}, dead time {params.deadtime:g} s"
                      + (f", power {params.power:g}" if params.ccmode == "iids" else ""))
            run.say(f"[{record.path.name}] --> [{path.name}] {record.title}")
        return run.result(self.plan(params), f"coincor {params.input} {params.records}")


class PowercorParams(_InOut, _Written):
    power: float = Field(0.975, gt=0, description="Exponent of the power law.")


@register
class Powercor(Task[PowercorParams]):
    name = "powercor"
    package = "iids"
    description = "Correct IIDS spectra for the dead time and the power law of its counts."
    Params = PowercorParams

    def _as(self, params: PowercorParams) -> CoincorParams:
        return CoincorParams(**params.model_dump())

    def plan(self, params: PowercorParams) -> list[Step]:
        return Coincor().plan(self._as(params))

    def execute(self, params: PowercorParams) -> TaskResult:
        return Coincor().execute(self._as(params))


# ----------------------------------------------------------------- the flat

class FlatfitParams(_Input, _Dead, _Written):
    output: str = Field(..., description="Root name of the flats: root.0000 for aperture 0, "
                                         "root.0001 for aperture 1.")
    function: Literal["chebyshev", "legendre", "spline3", "spline1"] = Field(
        "chebyshev", description="The curve that is fitted to the lamp's spectrum.")
    order: int = Field(6, ge=1, description="Its number of terms, or of pieces for the "
                                            "splines.")
    niter: int = Field(1, ge=1, description="Rounds of rejection.")
    lower: float = Field(2.0, ge=0, description="Reject what is this many sigmas below the "
                                                "fit.")
    upper: float = Field(2.0, ge=0, description="Reject what is this many sigmas above the "
                                                "fit.")
    ngrow: int = Field(0, ge=0, description="Reject this many pixels at each side too.")
    div_min: float = Field(1.0, description="What to divide by where the fit is zero.")
    interact: bool = Field(False, description="See the fit to the first aperture, and change "
                                              "it with the keys.")
    all_interact: bool = Field(False, description="The same for every aperture.")
    coincor: bool = Field(True, description="Correct the counts missed first, where it was "
                                            "not "
                                            "done yet.")
    cursor: str = Field("", description="The keys from a file instead of the window, 'x y wcs "
                                        "key value' a line, the value for o, l, u, s and n.")


KEYS = [("e", "errors"), ("f", "fit"), ("o", "order"), ("l", "lower sigma"),
        ("u", "upper sigma"), ("s", "both sigmas"), ("r", "start again"), ("i", "iterate"),
        ("n", "iterate n times"), ("?", "help"), ("/", "keys"), ("q", "done"),
        ("I", "interrupt")]


class FlatfitSession:
    """fit_spec: the graph of one aperture's fit, and its keys."""

    ASKS = {"o": "enter order", "l": "enter nr sigma", "u": "enter nr sigma",
            "s": "enter nr sigma", "n": "enter nr of iterations"}

    def __init__(self, fit: ids.FlatFit, niter: int, exposure, beam: int, ask=None,
                 errors: bool = False) -> None:
        self.fit, self.niter, self.ask = fit, niter, ask
        self.title = f"Flat Field Sum - {iraffmt.g(float(exposure))} seconds ap:{beam}"
        self.errors, self.done, self.said, self.lines = errors, False, "", []
        self.rounds, self.total, self.help = niter, 0, 0
        self.key("r")

    def _value(self, key: str, rest: str):
        text = rest.strip() or ((self.ask(self.ASKS[key]) or "") if self.ask else "").strip()
        try:
            value = int(text) if key in "on" else float(text)
        except ValueError:
            value = None
        if value is None or value < (1 if key in "on" else 0):
            self.said = (f"{key}: {self.ASKS[key]}, " + ("a whole number from 1"
                                                         if key in "on" else "0 or more"))
            return None
        return value

    def key(self, key: str, x: float = 0, y: float = 0, wcs: int = 0, rest: str = "") -> None:
        fit = self.fit
        if key in "ef":
            self.errors = key == "e"
        elif key in self.ASKS:
            value = self._value(key, rest)
            if value is None:
                return
            if key == "o":
                fit.order, fit.first = value, True
            elif key == "n":
                self.rounds = value
            else:
                fit.lower = value if key in "ls" else fit.lower
                fit.upper = value if key in "us" else fit.upper
        elif key == "r":
            fit.first = True
        elif key == "i":
            self.rounds = 1
        elif key == "q":
            self.done = True
            return
        elif key == "I":
            advice.fail("Interrupt", "nothing was written for this aperture nor for those "
                                     "after it; run it again when you are ready.")
        elif key == "?":
            self.said = "   ".join(f"{name} {what}" for name, what in KEYS)
            return
        elif key == "/":
            self.said = ("e=err plot  f=data plot  o=order  l=lower sigma  u=upper sigma  "
                         "s=both sigmas",
                         "r=incl reject  i=iterate  n=niterate  q=quit  ?=help  /=linehelp")[
                             self.help]
            self.help = 1 - self.help
            return
        else:
            self.said = f"'{key}' is not a key here"
            return
        if key not in "ef":
            if fit.first:
                self.total, self.rounds = 0, self.niter
            for _ in range(self.rounds):
                fit.iterate()
            self.total += self.rounds
        self.said = fit.status(self.errors)
        self.lines.append(self.said)

    @property
    def page(self):
        """plot_fit and plot_fit_er."""
        from ..core.gpage import Page

        fit, page = self.fit, Page()
        y = fit.errors() if self.errors else fit.y
        page.graph(1)
        page.view(0.15, 0.95, 0.20, 0.90)
        page.window(1, y.size, float(y.min()), float(y.max()))
        page.axes("Flat field fractional error in fit" if self.errors else self.title)
        page.line(fit.x, y)
        out = fit.weights == 0
        page.color = 2
        for x, value in zip(fit.x[out], y[out], strict=True):
            page.mark(x, value, "cross", 2.0)
        page.color = 3
        page.line(fit.x, np.zeros(y.size) if self.errors else fit.curve.vector_at(fit.x))
        page.color = 1
        return page


def _keys_of(path: str) -> list[tuple]:
    if not Path(path).is_file():
        advice.fail(f"cursor file '{path}' does not exist",
                    "write one key a line, 'x y wcs key', or leave it out for the window.",
                    FileNotFoundError)
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        words = cursorfile.words(line, 4)
        if len(words) >= 4:
            out.append((float(words[0]), float(words[1]), int(float(words[2])), words[3][0],
                        words[4] if len(words) > 4 else ""))
    return out


@register
class Flatfit(Task[FlatfitParams]):
    name = "flatfit"
    package = "iids"
    description = "Add lamp spectra by aperture and divide each sum by a smooth fit."
    Params = FlatfitParams

    def plan(self, params: FlatfitParams) -> list[Step]:
        return [Step("read", f"{params.input} {params.records}", why=WHY["records"]),
                Step("coincor", f"{params.ccmode}, {params.deadtime:g} s", why=WHY["missed"],
                     skipped=not params.coincor,
                     reason="" if params.coincor else "--no-coincor"),
                Step("add", "by aperture (BEAM-NUM)",
                     why="The more counts in the lamp, the less noise the flat puts in what "
                         "is "
                         "divided by it."),
                Step("fit", f"{params.function} of order {params.order}, {params.niter} "
                            "rounds "
                            f"of rejection at -{params.lower:g} and +{params.upper:g} sigma",
                     why=WHY["flat"]),
                Step("write", f"{params.output}.0000 and on",
                     why="The sum over the fit, one for each aperture, numbered as it is.")]

    def execute(self, params: FlatfitParams) -> TaskResult:
        run, groups = _run(self, params), {}
        run.say("Accumulating spectra --")
        for name in run.names():
            record = run.open(name)
            if record is None:
                continue
            run.one_line(record)
            beam = _beam(record)
            if params.coincor:
                y, var, _ = _corrected(run, record, params, record.y,
                                       None if record.var is None else record.var[0],
                                       record.exposure)
                record.data = y[None]
                record.var = None if var is None else var[None]
            groups.setdefault(beam, []).append(record)
            run.say(f"[{name}] added to aperture {beam}")
        targets = {beam: run.target(params.output, beam) for beam in groups}
        steps = self.plan(params)
        keys = iter(_keys_of(params.cursor)) if params.cursor else None
        order, lower, upper, niter = params.order, params.lower, params.upper, params.niter
        looked, errors = params.interact or params.all_interact, False
        for beam, group in sorted(groups.items()):
            total, var, bad = _sum(group, run.together(group))
            exposure = _exposures(group)
            fit = ids.FlatFit(total, params.function, order, lower, upper, params.ngrow)
            if looked:
                session = self._look(run, fit, niter, exposure, beam, keys, errors)
                order, lower, upper, niter = fit.order, fit.lower, fit.upper, session.total
                errors = session.errors
                looked = params.all_interact
            else:
                for _ in range(niter):
                    fit.iterate()
            flat = fit.normalized(params.div_min)
            header = group[-1].header.copy()
            header["OBJECT"] = f"Normalized flat:{group[0].title}"
            ids.set_exposure(header, exposure, "EXPOSURE")
            header["QF-FLAG"] = order
            if var is not None:
                with np.errstate(divide="ignore", invalid="ignore"):
                    var = np.where(total != 0, var * (flat / total) ** 2, 0)
            run.write(targets[beam], group[-1], flat, header, var, bad,
                      f"{len(group)} spectra over a {params.function} of order {order}")
            run.say(f"Fit for aperture {beam} --> [{params.output}.{beam:04d}]")
            step = next(s for s in steps if s.action == "fit")
            step.measured = {**(step.measured or {}), f"aperture {beam}": fit.status()}
            gone = int((fit.weights == 0).sum())
            if gone > 0.2 * total.size:
                run.warnings.append(advice.warn(
                    f"aperture {beam}: the fit left out {gone} of {total.size} pixels, which "
                    "is "
                    "many for a lamp",
                    "look at it with --interact; a higher --order or fewer rounds (--niter) "
                    "may follow the lamp better."))
        return run.result(steps, f"flatfit {params.input} {params.records}")

    def _look(self, run: _Run, fit, niter: int, exposure, beam: int, keys,
              errors: bool) -> FlatfitSession:
        from ..core import display, output

        if keys is not None:
            session = FlatfitSession(fit, niter, exposure, beam, errors=errors)
            for x, y, wcs, key, rest in keys:
                session.key(key, x, y, wcs, rest)
                if session.done:
                    break
        elif display._autodetect() == "native":
            from ..viewer import ask, page_panel

            session = FlatfitSession(fit, niter, exposure, beam, ask.line, errors)
            page_panel.run(session, KEYS, self.name)
        else:
            session = FlatfitSession(fit, niter, exposure, beam)
            run.outputs.append(session.page.write(
                output.directory(self.name) / f"flatfit.{beam:04d}.svg"))
            run.warnings.append(advice.note(
                "there is no screen to show the fit on: it went to a file, and was accepted "
                "as "
                "it is", "give the keys in a file, with --cursor, or change --order, --lower "
                         "and --upper."))
        run.said.extend(session.lines)
        return session


class FlatdivParams(_Input, _Dead, _Written):
    output: str = Field(..., description="Root name of the new spectra. The same root and "
                                         "numbers as the input's write over them.")
    flat_file: str = Field(..., description="Root name of the flats: root.0000 for aperture "
                                            "0, "
                                            "root.0001 for aperture 1.")
    start_rec: int = Field(1, ge=0, le=9999, description="Number of the first new spectrum.",
                           json_schema_extra=_POSITIONAL)
    coincor: bool = Field(True, description="Correct the counts missed first, where it was "
                                            "not "
                                            "done yet.")


@register
class Flatdiv(Task[FlatdivParams]):
    name = "flatdiv"
    package = "iids"
    description = "Divide spectra by the flat of their aperture."
    Params = FlatdivParams

    def plan(self, params: FlatdivParams) -> list[Step]:
        return [Step("read", f"{params.input} {params.records}", why=WHY["records"]),
                Step("coincor", f"{params.ccmode}, {params.deadtime:g} s", why=WHY["missed"],
                     skipped=not params.coincor,
                     reason="" if params.coincor else "--no-coincor"),
                Step("divide", f"by {params.flat_file}.0000, {params.flat_file}.0001...",
                     why="Each aperture by its own flat (BEAM-NUM): " + WHY["flat"]),
                Step("write", f"{params.output}.{params.start_rec:04d} and on",
                     why="With QD-FLAG 0, so that it is not done twice. A spectrum that is "
                         "skipped keeps its number, so that the names still match.")]

    def execute(self, params: FlatdivParams) -> TaskResult:
        run, flats = _run(self, params), {}
        for name in run.names():
            number = run.rec
            run.rec += 1
            record = run.open(name)
            if record is None:
                continue
            if record.flag("QD-FLAG") == 0:
                run.say(f"[{name}] already divided - ignored")
                continue
            beam = _beam(record)
            if beam not in flats:
                flats[beam] = self._flat(run, params, beam)
            flat, bad = flats[beam]
            path = run.target(params.output, number, own=record.path)
            n = min(record.data.shape[1], flat.size)
            if flat.size != record.data.shape[1]:
                run.warnings.append(advice.warn(
                    f"{name} has {record.data.shape[1]} pixels and its flat {flat.size}: only "
                    f"the first {n} were kept", "check that the flat is of the same setting."))
            lines, variances, flag = [], [], None
            for i, y in enumerate(record.data):
                var = None if record.var is None else record.var[i]
                if params.coincor:
                    y, var, flag = _corrected(run, record, params, y, var, record.exposure)
                lines.append(y[:n] / flat[:n])
                variances.append(None if var is None else
                                 var[:n] / flat[:n].astype(float) ** 2)
            header = record.header.copy()
            header["QD-FLAG"] = 0
            if flag is not None:
                header["CO-FLAG"] = flag
            dq = None if record.dq is None else record.dq[:, :n]
            if bad is not None:
                dq = np.broadcast_to(bad[:n], (len(lines), n)) if dq is None else dq | bad[:n]
            run.write(path, record, np.array(lines), header,
                      None if record.var is None else np.array(variances), dq,
                      f"divided by {params.flat_file}.{beam:04d}")
            run.say(f"writing [{params.output}.{number:04d}]: {record.title}")
        return run.result(self.plan(params), f"flatdiv {params.input} {params.records} by "
                                             f"{params.flat_file}")

    @staticmethod
    def _flat(run: _Run, params, beam: int):
        name = f"{params.flat_file}.{beam:04d}"
        try:
            record = ids.read(name)
        except OSError:
            advice.fail(f"there is no flat for aperture {beam} ({name})",
                        "make it with flatfit, from lamp spectra of every aperture, and give "
                        "its output root.", FileNotFoundError)
        flat, zero = record.y.copy(), record.y == 0
        if zero.any():
            run.warnings.append(advice.warn(
                f"{name} is zero at {int(zero.sum())} pixels, and there the spectra were left "
                "as they are", "look at the flat, with splot; a pixel with no light has no "
                               "flat."))
        flat[zero] = 1
        return flat, None if record.dq is None else record.dq[0]


# --------------------------------------------------------- beam switching

class _Extinction(TaskParams):
    observatory: str = Field("", description="Site for the airmass, when the header has none. "
                                             "Empty: OBSERVAT, or the reduction's default.")
    extinction: str = Field("onedstds$kpnoextinct.dat", description="Extinction table.")


class BswitchParams(_InOut, _Extinction, _Written):
    stats: str = Field("stats", description="File the count rates of each spectrum are added "
                                            "to. Empty writes none.")
    ids_mode: bool = Field(True, description="The objects and the skies come in quadruples, "
                                             "each aperture with one sky for each object. "
                                             "Off, "
                                             "as many as there are of each.")
    extinct: bool = Field(True, description="Correct the extinction, where it was not done "
                                            "yet.")
    weighting: bool = Field(False, description="Weigh each spectrum by its counts between "
                                               "wave1 and wave2.")
    subset: int = Field(32767, ge=1, description="Write a sum every so many spectra, instead "
                                                 "of one of them all.")
    wave1: float = Field(0.0, ge=0, description="Where the counts of the statistics start; 0, "
                                                "with the spectrum.")
    wave2: float = Field(0.0, ge=0, description="Where they end; 0, with the spectrum.")


class _Switch:
    """t_bswitch between two writings."""

    def __init__(self, run: _Run, params) -> None:
        self.run, self.p = run, params
        self.curve, self.site = None, None
        if params.extinct:
            from ..core import flux

            if not params.extinction.strip():
                advice.fail("the extinction cannot be corrected without its table",
                            "give --extinction, onedstds$ctioextinct.dat for one, or "
                            "--no-extinct.")
            self.curve = ids.Extinction(flux.read_extinction(params.extinction))
        self.beams: set[int] = set()
        self.seen, self.waves, self.stats = 0, None, []
        self.clear()

    def clear(self) -> None:
        self.objects: dict[int, ids.Side] = {}
        self.skies: dict[int, ids.Side] = {}
        self.pending: dict[int, list] = {}

    # ---- one spectrum
    def observe(self, record) -> ids.Observation:
        sh = record.shdr()
        if sh.dc != 0:
            advice.fail(f"{record.name}: Spectrum not dispersion corrected",
                        "put it on a linear scale of wavelength first, with dispcor.")
        if record.flag("BS-FLAG") == 1:
            advice.fail(f"{record.name}: Spectrum already beam-switched",
                        "give the spectra as they were before bswitch; BS-FLAG in the header "
                        "says it was done.")
        if sh.it is None or sh.it <= 0:
            advice.fail(f"{record.name} has no exposure time, and the rates need it",
                        "put EXPTIME in the header with hedit.")
        if not 0 <= sh.beam < ids.MAX_BEAMS:
            advice.fail(f"{record.name}: Illegal beam number ({sh.beam})",
                        f"BEAM-NUM goes from 0 to {ids.MAX_BEAMS - 1}.")
        extinct = self.p.extinct and sh.ec != 0
        if extinct and sh.w0 < 100:
            advice.fail(f"{record.name} starts at {sh.w0:g}, which is not Angstroms, and the "
                        "extinction table is in them",
                        "put the wavelengths in Angstroms, with dispcor, or give "
                        "--no-extinct.")
        return ids.Observation(record, sh, self._airmass(record) if extinct else None, extinct)

    def _airmass(self, record) -> float:
        value = ids.real(record.header, "AIRMASS")
        if value is not None and value >= 1:
            return value
        from ..core import observatory, stdstar

        header = record.header
        name = self.p.observatory
        site = observatory.find(name) if name else \
            observatory.from_header(header) or observatory.default()
        if site is None:
            advice.fail(f"{record.name} has no AIRMASS, and there is no site to work it out "
                        "for",
                        "give --observatory, or run setairmass first. 'harwood observatory' "
                        "lists the sites.")
        if self.site != site:
            self.site = site
            entry = observatory.entry(site.code) or {}
            for line in (f"# BSWITCH: Observatory parameters for {site.name}",
                         f"#\tlatitude = {entry.get('latitude', site.latitude)}"):
                self.run.say(line)
                self.stats.append(line)
        value = stdstar.airmass(*(ids.real(header, k) for k in ("RA", "DEC", "HA", "ST")),
                                site.latitude)
        if value is None:
            advice.fail(f"{record.name} has no AIRMASS, nor the RA, DEC and HA (or ST) to "
                        "work "
                        "it out from", "run setairmass, or put AIRMASS there with hedit.")
        return value

    def add(self, record) -> None:
        seen = self.observe(record)
        sh = seen.sh
        if self.waves is None:
            last = f32(f32(sh.w0) + f32(record.y.size - 1) * f32(sh.wp))
            self.waves = (self.p.wave1 or sh.w0, self.p.wave2 or float(last))
        self.beams.add(seen.beam)
        self.seen += 1
        flag = record.flag("OFLAG", 1)
        if self.p.ids_mode:
            if flag not in (0, 1):
                self.run.warnings.append(advice.warn(
                    f"{record.name} is neither object nor sky (OFLAG {flag}), and was left "
                    "out",
                    "set OFLAG to 1 for an object and 0 for a sky, with hedit."))
                return
            self._pair(seen, flag)
            if self.seen % (2 * len(self.beams)) == 0 and \
                    any(sum(s for s, _ in p) for p in self.pending.values()):
                advice.fail("Spectra are not in quadruples",
                            "each aperture needs a sky for each object, as they were taken; "
                            "check the records, or give --no-ids-mode, which takes any number "
                            "of each.")
        else:
            sides = self.objects if flag == 1 else self.skies
            side = sides.setdefault(seen.beam, ids.Side())
            y, var = seen.rate
            self._into(side, y, var, None if record.dq is None else record.dq[0], seen, [seen])

    def _pair(self, seen, flag: int) -> None:
        """add_spec, and the difference once there is a sky for each object."""
        pending = self.pending.setdefault(seen.beam, [])
        pending.append((1 if flag == 1 else -1, seen))
        if sum(sign for sign, _ in pending):
            return
        size = min(o.record.y.size for _, o in pending)
        total = None
        for sign, one in pending:
            y = f32(sign) * one.record.y[:size]
            total = y if total is None else total + y
        time = f32(seen.sh.it)
        times = {float(o.sh.it) for _, o in pending}
        if len(times) > 1:
            self.run.warnings.append(advice.problem(
                f"{', '.join(o.record.name for _, o in pending)} are not of one exposure "
                f"({min(times):g} to {max(times):g} s), and the pairs are subtracted as "
                "counts",
                "give --no-ids-mode, which divides each by its exposure first."))
        everyone = [o.record for _, o in pending]
        var = None
        if all(r.var is not None for r in everyone):
            var = sum(r.var[0][:size] for r in everyone) / float(time) ** 2
        objects = [o for sign, o in pending if sign == 1]
        side = self.objects.setdefault(seen.beam, ids.Side())
        self._into(side, total / time, var, _bad(everyone, size), seen, objects)
        self.pending[seen.beam] = []

    def _into(self, side, y, var, dq, seen, members) -> None:
        """The statistics of a rate, its extinction, its weight, and into the sum."""
        sh, latest = seen.sh, members[-1]
        count = ids.counts_in(y, *self.waves, sh.w0, sh.wp)
        if seen.extinct:
            factor = self.curve.factor(latest.airmass if latest.airmass is not None
                                       else seen.airmass, sh.w0, sh.wp, y.size)
            y = (y * factor).astype(f32)
            var = None if var is None else var * factor ** 2
        share = f32(count / f32(len(members)))
        side.add(y, var, dq, share if self.p.weighting else f32(1))
        for one in members:
            side.counts.append(share)
            side.names.append(one.record.name)
            side.exposure = f32(side.exposure + f32(one.sh.it))
            side.n += 1
        side.last = latest

    # ---- the sums
    def write(self) -> None:
        p, run = self.p, self.run
        for beam, pending in sorted(self.pending.items()):
            left = sum(sign for sign, _ in pending)
            if left:
                run.say("Non-equal number of obj-sky observations beam: "
                        f"{beam} - residual: {left}")
                run.warnings.append(advice.problem(
                    f"aperture {beam}: {', '.join(o.record.name for _, o in pending)} had no "
                    "partner and is not in the sum",
                    "check the records: each object needs its sky by the same aperture."))
        beams = sorted(set(self.objects) | set(self.skies))
        names = {}
        for beam in beams:
            obj, sky = self.objects.get(beam), self.skies.get(beam)
            if p.weighting:
                for side in (obj, sky):
                    if side is not None and not any(side.counts):
                        run.warnings.append(advice.problem(
                            f"aperture {beam}: no spectrum has counts between "
                            f"{self.waves[0]:g} "
                            f"and {self.waves[1]:g}, so none has any weight and the sum is "
                            "zero",
                            "give other --wave1 and --wave2, or no --weighting."))
            if obj is not None:
                obj.normalize(p.weighting)
            if sky is not None:
                scale = f32(1) if obj is None else f32(obj.exposure / sky.exposure)
                sky.normalize(p.weighting, scale)
            side = sky if obj is None else obj
            total, var, dq = side.total, side.var, side.dq
            if obj is not None and sky is not None:
                n = min(total.size, sky.total.size)
                total = total[:n] - sky.total[:n]
                var = None if var is None or sky.var is None else var[:n] + sky.var[:n]
                masks = [m[:n] for m in (dq, sky.dq) if m is not None]
                dq = None if not masks else np.bitwise_or.reduce(masks)
            elif not p.ids_mode and obj is None and sky.n > 1:
                run.warnings.append(advice.note(
                    f"aperture {beam} has only skies: what was written is their sum",
                    "nothing, if that is what you meant; if not, check OFLAG."))
            names[beam] = self._save(beam, side, total, var, dq, len(beams))
        if p.stats.strip():
            self._statistics(names)
        self.clear()

    def _save(self, beam: int, side, total, var, dq, nbeams: int) -> str:
        p, run, last = self.p, self.run, side.last
        name = f"{p.output}.{run.rec:04d}"
        path = run.target(p.output, run.rec)
        run.rec += 1
        run.say(f"writing: [{name}] {last.record.title}")
        header = last.record.header.copy()
        if p.subset > nbeams:
            header["BS-FLAG"] = 1
        ids.set_exposure(header, side.exposure, "EXPTIME")
        header["EX-FLAG"] = 0 if p.extinct else int(last.sh.ec)
        run.write(path, last.record, total, header, var, dq, f"from {', '.join(side.names)}")
        return name

    def _statistics(self, names) -> None:
        say = self.stats.append
        say(iraffmt.cnvtime())
        say("")
        if self.p.weighting:
            say("--> Using weighted averages <--")
            say("")
        for beam in sorted(self.beams):
            obj, sky = self.objects.get(beam), self.skies.get(beam)
            if obj is not None:
                peak = max(obj.counts)
                say(f"Object statistics for beam {beam} -->[{names[beam]}]")
                say(f"Title: {obj.last.record.title}")
                say(f"Obs  Relative CPS   Image{'':12}Peak CPS = "
                    f"{iraffmt.printf(float(peak), 'g', 3, 10):>10}")
                for k, (count, name) in enumerate(zip(obj.counts, obj.names, strict=True), 1):
                    say(f"{k:3d}    {self._relative(count, peak)}    [{name}]")
            if sky is not None:
                peak = max(sky.counts)
                say(f"Sky statistics for beam {beam}")
                say("Obs  Relative CPS   Peak CPS = "
                    f"{iraffmt.printf(float(peak), 'g', 3, 10):>10}")
                for k, count in enumerate(sky.counts, 1):
                    say(f"{k:3d}    {self._relative(count, peak)}")
            say("")
            say("")

    @staticmethod
    def _relative(count, peak) -> str:
        value = float(f32(count / (peak if peak != 0 else f32(1))))
        return f"{iraffmt.printf(value, 'f', 2, 8):>8}"


@register
class Bswitch(Task[BswitchParams]):
    name = "bswitch"
    package = "iids"
    description = "Take from the objects the sky seen by the same aperture."
    Params = BswitchParams

    def plan(self, params: BswitchParams) -> list[Step]:
        return [Step("read", f"{params.input} {params.records}", why=WHY["records"]),
                Step("subtract", "each object's sky, by aperture" if params.ids_mode else
                     "the mean sky from the mean object, by aperture",
                     why=WHY["beam"] + " " + WHY["rates"]),
                Step("extinct", params.extinction,
                     why="The air takes more light from what is seen lower in the sky, and "
                         "more "
                         "from the blue: each spectrum is corrected at its own airmass, "
                         "before "
                         "they are put together.",
                     skipped=not params.extinct,
                     reason="" if params.extinct else "--no-extinct"),
                Step("weigh", "by the count rate",
                     why="A spectrum taken through cloud has the same sky noise and less "
                         "light: weighed by its counts, it spoils the sum less.",
                     skipped=not params.weighting,
                     reason="" if params.weighting else "no --weighting"),
                Step("write", f"{params.output}.{params.start_rec:04d} and on",
                     why="One spectrum for each aperture, with the exposure of its objects.")]

    def execute(self, params: BswitchParams) -> TaskResult:
        run = _run(self, params)
        switch = _Switch(run, params)
        count = 0
        for name in run.names():
            try:
                record = ids.read(name)
            except OSError:
                advice.fail(f"[{name}] Image not found or header info not available",
                            "check the root and the numbers: a pair with one missing would "
                            "leave the others out of step.", FileNotFoundError)
            run.one_line(record)
            switch.add(record)
            run.say(f"[{name}] added")
            count += 1
            if count % params.subset == 0:
                switch.write()
        if count % params.subset:
            switch.write()
        if params.stats.strip() and switch.stats:
            with open(params.stats, "a", encoding="utf-8") as out:
                out.write("\n".join(switch.stats) + "\n")
            run.outputs.append(Path(params.stats))
        if not any(p.suffix == ".fits" for p in run.outputs):
            advice.fail("no aperture had an object and a sky, and nothing was written",
                        "check OFLAG (1 object, 0 sky) and BEAM-NUM, with slist1d.")
        return run.result(self.plan(params), f"bswitch {params.input} {params.records}")


class ExtinctParams(_InOut, _Extinction, _Written):
    pass


@register
class Extinct(Task[ExtinctParams]):
    name = "extinct"
    package = "iids"
    description = "Correct spectra for the light the atmosphere takes."
    Params = ExtinctParams

    def plan(self, params: ExtinctParams) -> list[Step]:
        return [Step("read", f"{params.input} {params.records}", why=WHY["records"]),
                Step("extinct", params.extinction,
                     why="Each pixel by 10 to the 0.4 times its extinction and the airmass: "
                         "the "
                         "spectrum as it would be above the air."),
                Step("write", f"{params.output}.{params.start_rec:04d} and on",
                     why="One for one, with EX-FLAG 0, so that it is not done twice.")]

    def execute(self, params: ExtinctParams) -> TaskResult:
        run = _run(self, params)
        switch = _Switch(run, BswitchParams(**params.model_dump(), stats="", ids_mode=False,
                                            subset=1))
        for name in run.names():
            record = run.open(name)
            if record is None:
                continue
            run.one_line(record)
            if record.flag("EX-FLAG") == 0:
                run.warnings.append(advice.note(
                    f"{name} already had its extinction corrected (EX-FLAG 0): it was copied",
                    "nothing, unless the flag is wrong; hedit can change it."))
            switch.add(record)
            run.say(f"[{name}] added")
            switch.write()
        return run.result(self.plan(params), f"extinct {params.input} {params.records}")


# --------------------------------------------------- the header, listed

class Slist1dParams(_Input):
    long_header: bool = Field(False, description="Everything the header says of the "
                                                 "reduction, "
                                                 "instead of a line.")


@register
class Slist1d(Task[Slist1dParams]):
    name = "slist1d"
    package = "iids"
    description = "List spectra kept one to a file: object or sky, exposure, flags."
    Params = Slist1dParams

    def plan(self, params: Slist1dParams) -> list[Step]:
        return [Step("list", f"{params.input} {params.records}",
                     why="o or s, object or sky (OFLAG), the exposure, the pixels and the "
                         "title. "
                         "With --long-header, the place, the times and the flags too: -1 is a "
                         "step that was not done.")]

    def execute(self, params: Slist1dParams) -> TaskResult:
        from ..core import images, odrecords

        run = _run(self, params)
        roots = [name for token in images.split_list(params.input)
                 for name in ([str(s) for s in images.expand(token)]
                              if any(c in token for c in "*?@") else [token])]
        for name in odrecords.names([r.removesuffix(".fits") if params.records.strip() else r
                                     for r in roots], params.records):
            record = run.open(name)
            if record is None:
                continue
            (self._long if params.long_header else self._short)(run, record)
        return run.result(self.plan(params))

    @staticmethod
    def _short(run, record) -> None:
        sh, flag = record.shdr(), record.flag("OFLAG", 1)
        lines = record.data.shape[0]
        time = "INDEF" if sh.it is None else str(int(sh.it)) if lines == 1 else \
            iraffmt.printf(float(sh.it), "f", 2, 6)
        kind = "o" if flag == 1 else "s"
        if lines == 1:
            run.say(f"[{record.name}]:{kind} {time:>4}s {sh.sn:4d}pts   {sh.title}")
        else:
            run.say(f"[{record.name}]:{kind} {time:>6}s {sh.sn:4d}pts {lines}spectra   "
                    f"{sh.title}")

    @staticmethod
    def _long(run, record) -> None:
        h, sh = record.header, record.shdr()

        def number(value, fmt, places):
            return "INDEF" if value is None else iraffmt.printf(float(f32(value)), fmt, places)

        def clock(key, places):
            value = ids.real(h, key)
            return "INDEF" if value is None else iraffmt.dtoc(float(f32(value)), places, "h")

        airmass = ids.real(h, "AIRMASS")
        airmass = None if airmass is None or airmass < 1 else airmass
        flag = record.flag("OFLAG", 1)
        kind = {1: f"oflag = OBJECT, beam_number = {sh.beam}",
                0: f"oflag = SKY,    beam_number = {sh.beam}"}.get(flag, "")
        for _ in range(record.data.shape[0]):
            for line in (
                    f"[{record.name}] {sh.sn:4d}pts {sh.title}", f"{kind},",
                    f"airmass = {number(airmass, 'f', 3)},".ljust(24)
                    + f"W0 = {number(sh.w0, 'f', 3)},   WPC = {number(sh.wp, 'g', 5)},"
                    + f"      ITM = {number(sh.it, 'f', 2)},",
                    f"NP1 = {sh.np1}, NP2 = {sh.np2},    UT = {clock('UT', 1)},"
                    + f"   ST = {clock('ST', 1)},",
                    f"HA = {clock('HA', 2)},        RA = {clock('RA', 2)},"
                    + f"   DEC = {clock('DEC', 1)},",
                    f"df = {record.flag('DF-FLAG')}, sm = {record.flag('SM-FLAG')}, "
                    f"qf = {record.flag('QF-FLAG')}, dc = {sh.dc}, "
                    f"qd = {record.flag('QD-FLAG')}, ex = {sh.ec}, "
                    f"bs = {record.flag('BS-FLAG')}, ca = {sh.fc}, "
                    f"co = {record.flag('CO-FLAG')}", ""):
                run.say(line)


# --------------------------------------------- the dispersion in the header

class CoefsParams(_Input):
    database: Path = Field(Path("."), description="Reduction directory holding database/.")


@register
class Coefs(Task[CoefsParams]):
    name = "coefs"
    package = "iids"
    description = "Take the dispersion the mountain left in the header to the database."
    Params = CoefsParams

    def plan(self, params: CoefsParams) -> list[Step]:
        return [Step("read", f"{params.input} {params.records}",
                     why="The reduction at the telescope left its Legendre terms in the "
                         "header, "
                         "DF1, DF2 and on, as many as DF-FLAG says."),
                Step("write", str(Path(params.database) / "database"),
                     why="As identify would have written them, for pixels 1 to 1024, so that "
                         "refspectra and dispcor can use them.")]

    def execute(self, params: CoefsParams) -> TaskResult:
        import re

        from ..core import database

        run = _run(self, params)
        for name in run.names():
            record = run.open(name)
            if record is None:
                continue
            n = record.flag("DF-FLAG")
            if n > 1:
                terms = [ids.real(record.header, f"DF{i}") for i in range(1, n + 1)]
                if None in terms:
                    advice.fail(f"{name}: DF-FLAG says {n} terms and "
                                f"DF{terms.index(None) + 1} "
                                "is not in the header",
                                "correct the header with hedit, or identify an arc instead.")
                name = name.removesuffix(".fits")
                path = database.path_for(name, params.database)
                before = path.read_text(encoding="utf-8") if path.exists() else ""
                if before.strip() and not re.search(r"^begin\s", before, re.M):
                    advice.fail(f"{path} already has a solution by harwood's identify",
                                "delete it first, if the header's is the one you want.",
                                FileExistsError)
                kept = [b for b in re.split(r"(?m)^(?=# )", before)
                        if not re.search(rf"(?m)^begin\tidentify {re.escape(name)}$", b)]
                rows = [2, n, 1, 1024]
                text = (f"# {iraffmt.cnvtime()}\nbegin\tidentify {name}\n\tid\t{name}\n"
                        f"\ttask\tidentify\n\timage\t{name}\n\tcoefficients\t{n + 4}\n"
                        + "".join(f"\t\t{v}\n" for v in rows)
                        + "".join(f"\t\t{iraffmt.printf(float(f32(t)), 'f', 4, 10):>10}\n"
                                  for t in terms) + "\n")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("".join(kept) + text, encoding="utf-8")
                if path not in run.outputs:
                    run.outputs.append(path)
            else:
                run.warnings.append(advice.warn(
                    f"{name} has no dispersion in its header (DF-FLAG {n})",
                    "identify an arc of the same night, with identify, and use that."))
            run.say(f"[{name}] {n if n > 1 else 0} coefficients written")
        return run.result(self.plan(params))


# ------------------------------------------------------- the whole reduction

class BatchredParams(TaskParams):
    input: str = Field(..., description="Root name of the spectra.")
    output: str = Field(..., description="Root name of the new ones: b before it is what "
                                         "bswitch makes, c calibrate, a addsets.")
    records: str = Field("", description="Record numbers of the objects, a group for each run "
                                         "of bswitch: 1-8;9-16.",
                         json_schema_extra=_POSITIONAL)
    stars: str = Field("", description="The standard stars and their records: "
                                       "hz44=1-4;feige34=9-12.")
    start_rec: int = Field(1, ge=0, le=9999, description="Number of the first new spectrum.")
    standard: bool = Field(True, description="Write the commands for standard.")
    sensfunc: bool = Field(True, description="Write the command for sensfunc.")
    bswitch: bool = Field(True, description="Write the commands for bswitch.")
    calibrate: bool = Field(True, description="Write the commands for calibrate.")
    addsets: bool = Field(True, description="Write the command for addsets.")
    std: str = Field("std", description="The standards' measurements, from standard to "
                                        "sensfunc.")
    caldir: str = Field("onedstds$iidscal/", description="Where the standards' magnitudes "
                                                         "are.")
    extinction: str = Field("onedstds$kpnoextinct.dat", description="Extinction table of the "
                                                                    "site.")
    stats: str = Field("stats", description="Log of sensfunc and statistics of bswitch.")
    sensitivity: str = Field("sens", description="Name of the sensitivity functions.")
    function: Literal["chebyshev", "legendre", "spline3", "spline1"] = Field(
        "chebyshev", description="The curve sensfunc fits.")
    order: int = Field(7, ge=1, description="Its order.")
    weight: bool = Field(False, description="bswitch's --weighting.")
    wave1: float = Field(0.0, ge=0, description="bswitch's --wave1.")
    wave2: float = Field(0.0, ge=0, description="bswitch's --wave2.")
    subset: int = Field(32767, ge=1, description="bswitch's --subset.")
    fnu: bool = Field(False, description="calibrate's --fnu.")
    script: Path = Field(Path("process.sh"), description="The file of commands.")
    append: bool = Field(False, description="Add to the file that is there: another night.")
    clobber: bool = Field(False, description="Write over the file that is there.")
    proceed: bool = Field(False, description="Run the commands as soon as they are written, "
                                             "as "
                                             "process does.")
    ttylog: str = Field("ttylog", description="Where process keeps what the tasks say.")


def _flags(**options) -> list[str]:
    out = []
    for name, value in options.items():
        name = "--" + name.replace("_", "-")
        if value is True:
            out.append(name)
        elif value is False:
            out.append(name.replace("--", "--no-", 1))
        else:
            out += [name, f"{value:g}" if isinstance(value, float) else str(value)]
    return out


@register
class Batchred(Task[BatchredParams]):
    name = "batchred"
    package = "iids"
    description = "Write the commands that reduce a night of IIDS or IRS spectra."
    Params = BatchredParams

    def plan(self, params: BatchredParams) -> list[Step]:
        def step(name, detail, why):
            asked = getattr(params, name)
            return Step(name, detail, why=why, skipped=not asked,
                        reason="" if asked else f"--no-{name}")

        return [step("standard", params.stars or "(no stars given)",
                     "The counts of stars whose flux is known, sky subtracted."),
                step("sensfunc", params.sensitivity,
                     "What turns counts into flux, for each aperture."),
                step("bswitch", f"{params.input} {params.records} to b{params.output}",
                     WHY["beam"]),
                step("calibrate", f"to c{params.output}",
                     "Into flux; the extinction was corrected by bswitch."),
                step("addsets", f"to a{params.output}",
                     "The two apertures saw the same object, and are averaged."),
                Step("write", str(params.script),
                     why="A command a line, to be read and changed before it is run with "
                         "process, or by the shell.")]

    def execute(self, params: BatchredParams) -> TaskResult:
        import shlex

        p = params
        script = Path(p.script)
        if script.exists() and not (p.append or p.clobber):
            advice.fail(f"A batch file already exists ({script})",
                        "give --append to add these commands to it, or --clobber to start "
                        "again.", FileExistsError)
        lines: list[list[str] | str] = []
        root = p.input
        if p.standard:
            lines.append("#---STANDARD---")
            stars = [s for s in p.stars.split(";") if s.strip()]
            if not stars:
                advice.fail("no standard stars were given",
                            "give --stars, 'hz44=1-4;feige34=9-12', or --no-standard if the "
                            "sensitivity is known.")
            for star in stars:
                name, equals, records = (part.strip() for part in star.partition("="))
                if not (name and equals and records):
                    advice.fail(f"'{star}' is not a star and its records",
                                "write the name in the calibration directory, = and the "
                                "numbers: hz44=1-4.")
                spectra = self._there(root, records)
                lines.append(["standard", ",".join(f"{s}.fits" for s in spectra),
                              p.std, *_flags(star_name=name, caldir=p.caldir,
                                      extinction=p.extinction, beam_switch=True)])
        if p.sensfunc:
            lines += ["#---SENSFUNC---",
                      ["sensfunc", p.std, *_flags(sensitivity=p.sensitivity,
                                           extinction=p.extinction,
                                           logfile=p.stats, function=p.function,
                                           order=p.order)]]
        groups = [g.strip() for g in p.records.split(";") if g.strip()]
        if (p.bswitch or p.calibrate or p.addsets) and not groups:
            advice.fail("no records were given",
                        "give the numbers of the objects after the roots, 1-8;9-16 for two "
                        "runs of bswitch.")
        rec = p.start_rec
        if p.bswitch:
            lines.append("#---BSWITCH---")
            for group in groups:
                count = self._count(root, group, p.subset)
                lines.append(["bswitch", root, group, f"b{p.output}", str(rec),
                              *_flags(stats=p.stats, extinction=p.extinction,
                                      weighting=p.weight, subset=p.subset, wave1=p.wave1,
                                      wave2=p.wave2)])
                rec += count
            root, numbers = f"b{p.output}", list(range(p.start_rec, rec))
        else:
            numbers = [n for group in groups for n in ids.in_order(group)]
        if p.calibrate:
            lines.append("#---CALIBRATE---")
            for n in numbers:
                lines.append(["calibrate", f"{root}.{n:04d}.fits", f"c{p.output}.{n:04d}.fits",
                              *_flags(extinct=False, sensitivity=p.sensitivity, fnu=p.fnu)])
            root = f"c{p.output}"
        if p.addsets:
            text = ",".join(map(str, numbers)) if not p.bswitch else \
                f"{numbers[0]}-{numbers[-1]}"
            lines += ["#---ADDSETS---", ["addsets", root, text, f"a{p.output}",
                                         str(p.start_rec), "--subset", "2"]]
        text = "\n".join(line if isinstance(line, str) else shlex.join(["harwood", *line])
                         for line in lines) + "\n"
        with open(script, "a" if p.append else "w", encoding="utf-8", newline="\n") as out:
            out.write(text)
        said = [*text.splitlines(), f"File generation complete - filename={script}"]
        result = TaskResult(outputs=[script], steps=self.plan(params), data={"text": said})
        if p.proceed:
            ran = Process().execute(ProcessParams(script=script, ttylog=p.ttylog))
            said.extend(ran.data["text"])
            result.outputs += ran.outputs
        return result

    @staticmethod
    def _there(root: str, records: str) -> list[str]:
        names = ids.names(root, records)
        missing = [n for n in names if not ids.file_of(n).is_file()]
        if missing:
            advice.fail(f"not found: {', '.join(missing[:5])}",
                        "check the root and the record numbers; the commands are written from "
                        "the headers.", FileNotFoundError)
        return names

    def _count(self, root: str, records: str, subset: int) -> int:
        """How many spectra a run of bswitch will write: one an aperture, at each subset."""
        from ..core import images

        names, total = self._there(root, records), 0
        for start in range(0, len(names), subset):
            beams = set()
            for name in names[start:start + subset]:
                header = images.read_header(str(ids.file_of(name)))
                beam = ids.real(header, "BEAM-NUM")
                beams.add(1 if beam is None else int(beam))
            total += len(beams)
        return total


class ProcessParams(TaskParams):
    script: Path = Field(Path("process.sh"), description="The file of commands batchred "
                                                         "wrote.",
                         json_schema_extra=_POSITIONAL)
    ttylog: str = Field("ttylog", description="File what the tasks say is added to. Empty, it "
                                              "is said here.")


@register
class Process(Task[ProcessParams]):
    name = "process"
    package = "iids"
    description = "Run the commands batchred wrote."
    Params = ProcessParams

    def _commands(self, params: ProcessParams) -> list[tuple[int, str, list[str]]]:
        """The commands, each a task of harwood's: nothing else is run from a file."""
        import shlex

        from ..core.registry import exists

        script = Path(params.script)
        if not script.is_file():
            advice.fail(f"there is no {script}", "write it with batchred.", FileNotFoundError)
        out = []
        for number, line in enumerate(script.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                words = shlex.split(line)
            except ValueError as error:
                advice.fail(f"{script}, line {number}: {error}", "close the quotes.")
            words = words[1:] if words[0] == "harwood" else words
            if not words or not exists(words[0]) or words[0] in ("process", "batchred"):
                advice.fail(f"{script}, line {number} is not a task of harwood's: "
                            f"{line.strip()}",
                            "leave in the file only harwood's tasks and their parameters, "
                            "one a "
                            "line; the shell can run the rest.")
            out.append((number, line.strip(), words))
        return out

    def plan(self, params: ProcessParams) -> list[Step]:
        return [Step(words[0], " ".join(words[1:]), why="As it is in the file.")
                for _, _, words in self._commands(params)]

    def execute(self, params: ProcessParams) -> TaskResult:
        import contextlib
        import io

        from ..cli.line import strip_ansi
        from ..cli.session import _run as run_line

        commands, said, log = self._commands(params), [], []
        failed = None
        for number, line, _ in commands:
            heard = io.StringIO()
            with contextlib.redirect_stdout(heard), contextlib.redirect_stderr(heard):
                good = run_line(line)
            text = strip_ansi(heard.getvalue()).rstrip()
            log += [f"% {line}", *([text] if text else [])]
            if not good:
                failed = (number, line, text)
                break
            said.append(f"{line.removeprefix('harwood ').split()[0]}: done")
        outputs = []
        if params.ttylog.strip():
            with open(params.ttylog, "a", encoding="utf-8") as out:
                out.write("\n".join(log) + "\n")
            outputs.append(Path(params.ttylog))
        else:
            said = log
        if failed:
            tail = " ".join(failed[2].rpartition("stopped")[2].partition("-> try")[0].split())
            advice.fail(f"line {failed[0]} of {params.script} failed: {failed[1]}: {tail}",
                        f"see {params.ttylog or 'what it said'}; correct it, and take from "
                        "the "
                        "file the lines that were done before running it again.")
        return TaskResult(outputs=outputs, steps=self.plan(params), data={"text": said})
