"""quadred -- frames of a CCD read out by two or four amplifiers at once.

Each amplifier has its own bias level, its own overscan and its own gain, and their parts
of the chip come side by side in one image. quadproc is ccdproc with the parts taken apart
for the overscan and the trim, and put together again for the rest.

From iraf-community 2.18: noao/imred/quadred/src/quad. See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field

from ..core import advice, quadgeom
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult, format_field
from .ccdred import (
    _RUN,
    CcdProc,
    CcdProcParams,
    _already,
    _finish,
    _Frame,
    _instrument,
    _mark,
    _needed,
    _output_type,
    _peek,
    _process,
    _real_card,
    _Run,
    _stamp,
    _survey,
)
from .imcombine import CcdCombineParams, _make_preset

WHY = {
    "amplifiers": "Each amplifier adds its own bias level and has its own gain, so the image "
                  "is taken apart, each part corrected with its own overscan, and put "
                  "together again. From then on it is one image of the chip, and the bias, "
                  "the dark and the flat are done to it whole.",
    "split": "One image for each amplifier, with the sections of its part in the header, is "
             "what any task that knows of one amplifier can work on.",
    "join": "The parts go side by side by their labels, and the header says where each one "
            "is.",
    "scale": "In electrons the parts of the image are on the same scale: a step between them "
             "that is not in the sky is a gain that is off.",
    "sections": "The header has the sections of each amplifier, or those of the whole image, "
                "which are shared among them.",
    "reflect": "The place given for the first amplifier, as far from the corner where each "
               "one starts to read: the same pixels of the readout for them all.",
    "gain": "The noise of the light grows as the square root of the electrons and the read "
            "noise does not, so the difference of two equal flats, less that of two zeros, "
            "says how many electrons a count is. The differences leave out whatever is the "
            "same in both.",
    "histogram": "A stuck bit, a gain that is off or an amplifier that saturates before the "
                 "others shows in the shape of its histogram beside theirs.",
}

_POSITIONAL = {"positional": True}


def _whole_number(what: str):
    return Field(None, ge=0, description=what)


class _Margins(TaskParams):
    xskip1: int | None = _whole_number(
        "Pixels to leave out of the overscan on the side of the data, in place of what the "
        "header says.")
    xskip2: int | None = _whole_number("The same, on the side away from the data.")
    xtrim1: int | None = _whole_number(
        "Columns to trim at the left edge of the data, in place of the header's trim "
        "section.")
    xtrim2: int | None = _whole_number("The same, at the right edge.")
    ytrim1: int | None = _whole_number("Lines to trim at the bottom.")
    ytrim2: int | None = _whole_number("Lines to trim at the top.")


MARGINS = ("xskip1", "xskip2", "xtrim1", "xtrim2", "ytrim1", "ytrim2")


def _margins(params) -> dict:
    return {name: getattr(params, name) for name in MARGINS}


def _inst(name: str | None = None):
    from ..core import instrument

    return instrument.load(name) if name else instrument.from_project()


def _geometry(header, shape, params=None, inst=None, **sections):
    geo = quadgeom.geometry(header, shape, inst or _inst(), **sections)
    if params is not None and not geo.reduced:
        quadgeom.margins(geo, **_margins(params))
    return geo


def _describe(geo, window: str = "trimsec") -> str:
    boxes = [(amp.name, quadgeom.overlap(geo, amp, window)) for amp in geo.amps]
    return ", ".join(f"{name} {quadgeom.text(box)}" for name, box in boxes if box)


# ------------------------------------------------------------- quadproc

class QuadProcParams(CcdProcParams, _Margins):
    """ccdproc's parameters, and the margins of the overscan and of the trim."""


@register
class QuadProc(CcdProc):
    """IRAF's quadproc: qproc's overscan, trim and fixpix of each amplifier's part, and
    ccdproc's other steps on the whole."""

    name = "quadproc"
    package = "quadred"
    description = "Process images read out by several amplifiers, each with its overscan."
    Params = QuadProcParams

    def _doubts(self, params, survey) -> list:
        return []

    def _several(self, params, header, inst) -> bool:
        """qpselect: more than one amplifier, and not trimmed yet."""
        if not (params.overscan or params.trim or params.fixpix) or _already(header, "trim"):
            return False
        return quadgeom.readouts(header, inst) > 1 or any(
            value is not None for value in _margins(params).values())

    def _plan(self, params, specs, survey) -> list[Step]:
        steps = super()._plan(params, specs, survey)
        spec = (survey["targets"] or specs)[0]
        header = _peek(spec)
        if not self._several(params, header, survey["instrument"]):
            return steps
        geo = self._geometry(params, header, _size(spec), survey["instrument"])
        for step in steps:
            window = {"overscan": "biassec", "trim": "trimsec"}.get(step.action)
            if window and not step.skipped:
                step.detail = _describe(geo, window) + (
                    f"; {params.function} order {params.order}" if window == "biassec" else "")
        steps.insert(1, _amplifiers(geo))
        return steps

    @staticmethod
    def _geometry(params, header, shape, inst):
        return _geometry(header, shape, params, inst, trimsec=params.trimsec or "",
                         biassec=params.biassec or "")

    def _first(self, params, specs, survey) -> dict:
        """qproc over the calibrations that will be used, and then over the images."""
        run = _RUN.get()
        inst = survey["instrument"]
        wanted, needed = [], _needed(survey)
        for flag, key in (("zerocor", "zero"), ("darkcor", "dark")):
            if flag in needed and getattr(params, flag) and survey[key]:
                wanted.append((survey[key], key))
        for flag, key in (("flatcor", "flat"), ("illumcor", "illum"),
                          ("fringecor", "fringe")):
            if flag in needed and getattr(params, flag):
                given = getattr(params, key)
                wanted.extend((path, key) for path in
                              ([given] if given else survey[f"{key}s"].values()))
        wanted.extend((spec, survey["kinds"][spec]) for spec in survey["targets"])
        for spec, kind in wanted:
            if str(spec) not in run.ready and self._several(params, _peek(spec), inst):
                run.ready[str(spec)] = self._parts(spec, kind, params, inst)
        return _survey(specs, params) if run.ready else survey

    def _parts(self, spec, kind: str, params, inst) -> _Frame:
        """One image through qproc: the frame ccdproc goes on with."""
        run = _RUN.get()
        whole = _Frame.load(spec)
        geo = self._geometry(params, whole.header, whole.data.shape, inst)
        missing = [amp.name for amp in geo.amps if amp.phantom]
        if missing:
            advice.fail(f"{spec}: the header has no trim section for amplifier "
                        f"{', '.join(missing)}, as when it was not read",
                        "without one of its parts the image cannot be put together: process "
                        "the parts there are, from harwood quadsplit, with ccdproc")
        name = str(spec)
        quadgeom.check_ccd(geo, name)
        run.log(name, [_stamp(geo.describe())])
        given, state, only = run.current, run.state, ("fixpix", "overscan", "trim")
        if params.overscan and not _already(whole.header, "overscan") and \
                run.ask(f"Fit overscan vector for {name} interactively") in ("yes", "YES"):
            asked = run.state
            run.state = "YES"
        else:
            asked = run.state
            run.state = "NO"
        inner = params.model_copy(update={"biassec": None, "trimsec": None})
        parts, notes, steps = [], [], []
        try:
            for amp in geo.amps:
                cut = amp.slices
                part = _Frame(whole.data[cut], quadgeom.piece_header(whole.header, geo, amp),
                              None if whole.var is None else whole.var[cut],
                              whole.dq[cut].copy(), whole.path)
                run.current = f"{name}.{amp.name}"
                own = inner.model_copy(update=_own_noise(whole.header, amp, params, inst))
                did = _process(part, own, inst, {}, only=only, kind=kind)
                _finish(part, kind, did, params.model_copy(update={"readcor": False}))
                part.data = np.asarray(_output_type(part.data, spec, params.pixeltype)[0])
                parts.append(part)
                notes.append({step.action: getattr(step, "iraf", "") for step in did
                              if not step.skipped})
                for step in did:
                    step.action = f"{amp.name}: {step.action}"
                    step.iraf = ""
                steps.extend(did)
        finally:
            run.current = given
            run.state = asked if state in ("no", "yes") else state
        frame = self._whole(name, whole, geo, parts, notes)
        if params.fixpix and not _already(frame.header, "fixpix"):
            _mark(frame.header, "fixpix", f"Bad pixel file is {params.bpm or params.fixfile}")
        frame.before = (_amplifiers(geo), *steps)
        frame.did = frozenset(flag for flag in only if getattr(params, flag))
        return frame

    @staticmethod
    def _whole(name, whole, geo, parts, notes) -> _Frame:
        """quadjoin of the parts, in memory, with what was done to each in the header."""
        run, inst = _RUN.get(), _instrument()
        new = quadgeom.assemble([amp.name for amp in geo.amps],
                                [part.data.shape for part in parts],
                                [part.header for part in parts])
        header = quadgeom.joined_header(parts[0].header, new,
                                        _already(parts[0].header, "trim"))
        if "overscan" in notes[0]:
            lines = []
            for amp, note in zip(geo.amps, notes, strict=True):
                value = note["overscan"].partition("=")[2]
                what = "mean" if _is_number(value) else "function"
                lines.append((amp.name, "Overscan section is "
                              f"{quadgeom.text(amp.inside(amp.bias))} with {what}={value}"))
            _by_amplifier(header, inst.keyword("overscan"), lines, run)
            _mark(header, "overscan", "Overscan corrected")
        if "trim" in notes[0]:
            _by_amplifier(header, inst.keyword("trim"), [
                (amp.name, f"Trim data section is {quadgeom.text(amp.inside(amp.trim))}")
                for amp in geo.amps], run)
            _mark(header, "trim", "Trimmed")
        fixed = next((note["fixpix"] for note in notes if note.get("fixpix")), None)
        if fixed:
            header[inst.keyword("fixpix")] = fixed[:68]
            run.log(name, [fixed])
        if "CCDMEAN" in parts[0].header and all("CCDMEAN" in p.header for p in parts):
            total = np.float32(0.0)
            for amp, part in zip(geo.amps, parts, strict=True):
                header[f"CCDMEA{amp.name}"[:8]] = part.header["CCDMEAN"]
                total = np.float32(total + np.float32(part.header["CCDMEAN"]))
            header["CCDMEAN"] = (_real_card(np.float32(total / np.float32(len(parts)))),
                                 "mean of the amplifiers' means")
        run.log(name, [_stamp(geo.describe())])
        return _Frame(_joined(new, [part.data for part in parts]), header,
                      _joined(new, [part.var for part in parts]),
                      _joined(new, [part.dq for part in parts]), whole.path,
                      stacked=whole.stacked)


def _own_noise(header, amp, params, inst) -> dict:
    """The gain and the read noise that the header has for this amplifier, as Arcon's
    GTGAIN11 and GTRON11, when there is not one for the image."""
    found = {}
    for name, parameter, root in (("gain", "gain", "GTGAIN"),
                                  ("readnoise", "rdnoise", "GTRON")):
        if getattr(params, name) is None and inst.value(header, parameter) is None and \
                _is_number(str(header.get(root + amp.name, ""))):
            found[name] = float(header[root + amp.name])
    return found


def _amplifiers(geo) -> Step:
    return Step("amplifiers", f"{geo.describe()}: {' '.join(amp.name for amp in geo.amps)}",
                why=WHY["amplifiers"], measured={"amplifiers": f"{len(geo.amps)}"})


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _size(spec) -> tuple[int, int]:
    from ..core import images

    return images.read(spec)[0].shape[-2:]


def _by_amplifier(header, key: str, lines, run) -> None:
    """merge_overscan and merge_trim: OVERSC11, TRIM11 and the others', and the log."""
    for name, line in lines:
        line = _stamp(line)
        header[f"{key[:6]}{name}"[:8]] = line[:68]
        run.log(f"    AMP{name}", [line])


def _joined(geo, planes):
    if any(plane is None for plane in planes):
        return None
    out = np.zeros((geo.ny, geo.nx), np.result_type(*planes))
    for amp, plane in zip(geo.amps, planes, strict=True):
        out[amp.slices] = plane
    return out


# ------------------------------------------------- quadsplit and quadjoin

class _InPackage(TaskParams):
    """What every task of quadred reads from its package."""

    instrument: str | None = Field(
        None, description="Header translation to use, such as 'ccddb$ctio/ccd.dat'. Taken "
                          "from the project file when not given.")
    logfile: str = Field("logfile", description="IRAF's text log, a line for each image. "
                                                "Empty keeps none.")
    verbose: bool = Field(False, description="Print those lines on the terminal too.")


class QuadsplitParams(_InPackage, _Margins):
    input: str = Field(..., description="The image, read out by several amplifiers.",
                       json_schema_extra=_POSITIONAL)
    output: str = Field("", description="Root of the names of the parts: root.11.fits, "
                                        "root.12.fits. Left out, the image's own name.")
    clobber: bool = Field(True, description="Write over parts that are already there.")
    format: Literal["harwood", "iraf"] = format_field()


def _root(name: str) -> str:
    from ..core import images

    return images.strip_suffix(images.split_brackets(str(name))[0])


@register
class Quadsplit(Task[QuadsplitParams]):
    """IRAF's quadsplit: one image for the part of each amplifier."""

    name = "quadsplit"
    package = "quadred"
    description = "Take an image apart, one image for each amplifier that read it."
    Params = QuadsplitParams

    def _read(self, params):
        frame = _Frame.load(params.input)
        geo = _geometry(frame.header, frame.data.shape, params, _inst(params.instrument))
        root = params.output.strip() or _root(params.input)
        return frame, geo, _root(root)

    def plan(self, params: QuadsplitParams) -> list[Step]:
        _, geo, root = self._read(params)
        return self._steps(params, geo, root)

    @staticmethod
    def _steps(params, geo, root) -> list[Step]:
        return [Step("split", f"{params.input}, {geo.describe()}: " + ", ".join(
            f"{root}.{amp.name}.fits {quadgeom.text(amp.ampsec)}"
            for amp in geo.amps if not amp.phantom), why=WHY["split"])]

    def execute(self, params: QuadsplitParams) -> TaskResult:
        from ..core import images, provenance

        frame, geo, root = self._read(params)
        parts = [amp for amp in geo.amps if not amp.phantom]
        names = [Path(f"{root}.{amp.name}.fits") for amp in parts]
        there = [str(name) for name in names if name.exists()]
        if there and not params.clobber:
            advice.fail(f"{', '.join(there)} already there, and --no-clobber keeps it",
                        "leave --no-clobber out to write over it, or give another --output",
                        FileExistsError)
        warnings = []
        if len(parts) < len(geo.amps):
            warnings.append(advice.warn(
                "no part was written for amplifier "
                f"{', '.join(a.name for a in geo.amps if a.phantom)}: it has no trim section "
                "in the header, as when it was not read.",
                "if it was, write its TSEC keyword with harwood hedit and split again."))
        kind = images.iraf_type(images.read_header(params.input))
        for amp, name in zip(parts, names, strict=True):
            cut = amp.slices
            header = quadgeom.piece_header(frame.header, geo, amp)
            provenance.stamp_header(header, [f"quadsplit: amplifier {amp.name} of "
                                             f"{params.input}{quadgeom.text(amp.ampsec)}"])
            _write(name, images.as_type(frame.data[cut], kind), header,
                   None if frame.var is None else frame.var[cut], frame.dq[cut],
                   params.format)
        _Run(_inst(params.instrument), params.verbose, params.logfile).log(
            params.input, [_stamp(geo.describe())])
        return TaskResult(outputs=names, steps=self._steps(params, geo, root),
                          warnings=warnings, data={"parts": len(parts)})


def _write(path, data, header, var, quality, format: str) -> None:
    """One HDU while there is only the pixels to keep, as the raw image came."""
    from ..core import mef

    plain = var is None and not np.any(quality)
    for key in ("BSCALE", "BZERO"):
        header.remove(key, ignore_missing=True)
    mef.save(path, data, header, var, quality, format="iraf" if plain else format,
             keep_type=True)


class QuadjoinParams(_InPackage):
    input: str = Field(..., description="Root of the parts' names: obj for obj.11.fits, "
                                        "obj.12.fits.", json_schema_extra=_POSITIONAL)
    output: str = Field("", description="The image to write. Left out, root.fits, the name "
                                        "of the one they were taken from.")
    delete: bool = Field(True, description="Delete the parts once they are joined.")
    inplace: bool = Field(False, description="With no --output, write over root.fits, as "
                                             "IRAF does. The original is gone, unless "
                                             "--backup keeps it.")
    backup: str = Field("", description="Keep the original under this prefix: 'B' makes "
                                        "Bobj.fits. Implies --inplace.")
    format: Literal["harwood", "iraf"] = format_field()


@register
class Quadjoin(Task[QuadjoinParams]):
    """IRAF's quadjoin: the parts quadsplit made, side by side again."""

    name = "quadjoin"
    package = "quadred"
    description = "Join the parts of an image that quadsplit took apart."
    Params = QuadjoinParams

    @staticmethod
    def _parts(params) -> list[tuple[str, Path]]:
        from ..core import images

        root = Path(_root(params.input))
        found = [(name.name[len(root.name) + 1:-5], name)
                 for name in sorted(root.parent.glob(f"{_literal(root.name)}.*.fits"))]
        found = [(label, name) for label, name in found
                 if label.isalnum() and len(label) <= 2]
        if not found:
            advice.fail(f"there is no part of {params.input}",
                        f"they are {root}.11.fits, {root}.12.fits and so on, as harwood "
                        "quadsplit writes them", FileNotFoundError)
        named = str(images.read_header(str(found[0][1])).get("AMPLIST", "")).split()
        found = [(label, name) for label, name in found if not named or label in named]
        return sorted(found, key=lambda part: quadgeom._order(part[0]))

    @staticmethod
    def _target(params) -> Path:
        from ..core import images

        if not params.output.strip():
            return Path(_root(params.input) + ".fits")
        name = Path(params.output.strip())
        return name if images.is_fits_name(name) else Path(f"{name}.fits")

    def plan(self, params: QuadjoinParams) -> list[Step]:
        parts = self._parts(params)
        return [Step("join", f"{', '.join(str(name) for _, name in parts)} -> "
                             f"{self._target(params)}", why=WHY["join"])]

    def execute(self, params: QuadjoinParams) -> TaskResult:
        from ..core import provenance
        from .ccdred import _backup

        steps = self.plan(params)
        parts, target = self._parts(params), self._target(params)
        backup = params.backup.strip()
        replaces = not params.output.strip() and target.exists()
        if replaces and not params.inplace and not backup:
            advice.fail(f"{target} is there, and joining the parts would write over it",
                        "give --output another name, --backup B to keep the original as "
                        f"B{target.name}, or --inplace to lose it", FileExistsError)
        frames = [_Frame.load(name) for _, name in parts]
        geo = quadgeom.assemble([label for label, _ in parts],
                                [frame.data.shape for frame in frames],
                                [frame.header for frame in frames])
        inst = _inst(params.instrument)
        run = _Run(inst, params.verbose, params.logfile)
        header = quadgeom.joined_header(frames[0].header, geo,
                                        inst.flag(frames[0].header, "trim"))
        self._history(header, geo, frames, inst, run)
        provenance.stamp_header(header, ["quadjoin: " + " ".join(
            name.name for _, name in parts)])
        outputs = [target]
        if replaces and backup:
            outputs.append(_backup(str(target), target, backup))
        from ..core import images

        kind = images.iraf_type(images.read_header(str(parts[0][1])))
        _write(target, images.as_type(_joined(geo, [f.data for f in frames]), kind), header,
               _joined(geo, [f.var for f in frames]), _joined(geo, [f.dq for f in frames]),
               params.format)
        run.log(_root(params.input), [_stamp(geo.describe())])
        if params.delete:
            for _, name in parts:
                name.unlink()
        return TaskResult(outputs=outputs, steps=steps, data={"parts": len(parts)})

    @staticmethod
    def _history(header, geo, frames, inst, run) -> None:
        """merge_overscan, merge_trim and the means, for parts that ccdproc corrected."""
        for flag, root in (("overscan", "BSEC"), ("trim", "TSEC")):
            if not inst.flag(header, flag):
                continue
            key, lines = inst.keyword(flag), []
            for amp, frame in zip(geo.amps, frames, strict=True):
                if inst.flag(frame.header, flag):
                    line = str(frame.header[key])
                    own = str(frame.header.get(root + amp.name, ""))
                    lines.append((amp.name, _in_whole(line, own)))
            _by_amplifier(header, key, lines, run)
            header[key] = _stamp("Trimmed" if flag == "trim" else "Overscan corrected")
        _mean(header, geo, frames)


def _in_whole(line: str, own: str) -> str:
    """ccdproc's line without its date, and with the section counted in the whole image
    when the header has it."""
    import re

    found = re.search(r"(Overscan|Trim data) section is (\[[^]]*\])(.*)", line)
    if not found:
        return line
    return f"{found[1]} section is {own or found[2]}{found[3]}"


def _mean(header, geo, frames) -> None:
    """CCDMEAN of the whole, the mean of the parts', which stay as CCDMEA11 and so on."""
    if not all("CCDMEAN" in frame.header for frame in frames):
        return
    total = np.float32(0.0)
    for amp, frame in zip(geo.amps, frames, strict=True):
        value = np.float32(frame.header["CCDMEAN"])
        header[f"CCDMEA{amp.name}"[:8]] = _real_card(value)
        total = np.float32(total + value)
    header["CCDMEAN"] = (_real_card(np.float32(total / np.float32(len(frames)))),
                         "mean of the amplifiers' means")


def _literal(name: str) -> str:
    import glob

    return glob.escape(name)


# ------------------------------------------------------------ quadscale

class QuadscaleParams(TaskParams):
    input: str = Field(..., description="The image, raw or processed by quadproc.",
                       json_schema_extra=_POSITIONAL)
    output: str = Field(..., description="The image to write, in real.",
                        json_schema_extra=_POSITIONAL)
    gain11: float = Field(1.0, description="Factor of amplifier 11, the lower left one.")
    gain12: float = Field(1.0, description="Factor of 12, the lower right one.")
    gain21: float = Field(1.0, description="Factor of 21, the upper left one.")
    gain22: float = Field(1.0, description="Factor of 22, the upper right one.")
    opperation: Literal["multiply", "divide"] = Field(
        "multiply", description="Multiply by the factors, as to go to electrons, or divide. "
                                "The name is spelt as IRAF spells it.")
    instrument: str | None = _InPackage.model_fields["instrument"]
    format: Literal["harwood", "iraf"] = format_field()


@register
class Quadscale(Task[QuadscaleParams]):
    """IRAF's quadscale: each amplifier's part times its own factor."""

    name = "quadscale"
    package = "quadred"
    description = "Multiply or divide the part of each amplifier by its own factor."
    Params = QuadscaleParams

    @staticmethod
    def _factors(params, geo) -> list[float]:
        known = {"11": params.gain11, "12": params.gain12, "21": params.gain21,
                 "22": params.gain22}
        factors = []
        for amp in geo.amps:
            corner = ("1" if amp.lower else "2") + ("1" if amp.left else "2")
            factors.append(known.get(amp.name, known[corner]))
        if params.opperation == "divide" and any(abs(f) < 1e-7 for f in factors):
            advice.fail("one of the factors to divide by is zero",
                        "give the gain of each amplifier, as harwood gainmeasure finds it")
        return factors

    def plan(self, params: QuadscaleParams) -> list[Step]:
        header = _peek(params.input)
        return self._steps(params, _geometry(header, _size(params.input),
                                             inst=_inst(params.instrument)))

    def _steps(self, params, geo) -> list[Step]:
        sign = "x" if params.opperation == "multiply" else "/"
        return [Step("scale", ", ".join(f"{amp.name} {sign} {factor:g}" for amp, factor in zip(
            geo.amps, self._factors(params, geo), strict=True)), why=WHY["scale"])]

    def execute(self, params: QuadscaleParams) -> TaskResult:
        from ..core import images, mef, provenance

        frame = _Frame.load(params.input)
        geo = _geometry(frame.header, frame.data.shape, inst=_inst(params.instrument))
        factors = self._factors(params, geo)
        steps = self._steps(params, geo)
        data = frame.data.astype(np.float32)
        var = None if frame.var is None else frame.var.copy()
        for amp, factor in zip(geo.amps, factors, strict=True):
            factor = np.float32(factor)
            if params.opperation == "multiply":
                data[amp.slices] *= factor
            else:
                data[amp.slices] /= factor
                factor = 1 / factor
            if var is not None:
                var[amp.slices] *= float(factor) ** 2
        target = Path(params.output)
        if not images.is_fits_name(target):
            target = Path(f"{target}.fits")
        provenance.stamp_header(frame.header, [f"quadscale: {steps[0].detail}"])
        if var is None and not np.any(frame.dq):
            _write(target, data, frame.header, None, frame.dq, params.format)
        else:
            mef.save(target, data, frame.header, var, frame.dq, format=params.format)
        return TaskResult(outputs=[target], steps=steps, data={"amplifiers": len(geo.amps)})


# --------------------------------------------------------- quadsections

class _Windowed(TaskParams):
    window: Literal["datasec", "trimsec", "biassec", "reflect", "duplicate"] = Field(
        "datasec", description="Which part of each amplifier's: its data, what is left "
                               "after the trim, its overscan; or --section carried from the "
                               "first amplifier to the same place of the others, turned about "
                               "as they read (reflect) or not (duplicate).")
    section: str = Field("", description="Only what is inside this section, '[x1:x2,y1:y2]', "
                                         "when the image's name has none.")


class QuadsectionsParams(_Windowed, _Margins):
    images: list[str] = Field(..., description="The images. Globs, @lists and sections.",
                              json_schema_extra=_POSITIONAL)
    template: str = Field("", description="What to write for each section: $I is the image, "
                                          "$S the section, $A the amplifier, \\n a new line "
                                          "and %20t goes to column 20. Left out, '$I$S\\n'.")
    instrument: str | None = _InPackage.model_fields["instrument"]


def _sections(name: str, window: str, wanted: str, params=None, inst=None):
    """quadsections: (image, amplifier, box) for each part of one image."""
    from ..core import images

    image, brackets = str(name), wanted
    if images.parse(name).section:
        image, _, own = str(name).strip().rpartition("[")
        brackets = f"[{own}"
    header = _peek(image)
    geo = _geometry(header, _size(image), params, inst)
    if window == "biassec" and geo.reduced:
        return []
    boxes = ((amp, quadgeom.overlap(geo, amp, window, brackets)) for amp in geo.amps)
    return [(image, amp.name, quadgeom.text(box)) for amp, box in boxes if box]


def _expand(names) -> list[str]:
    """The images, by the names given: harwood's own say .fits where none was typed."""
    from ..core import images

    out = []
    for name in names:
        found = [str(spec) for spec in images.expand([name])]
        plain = len(found) == 1 and not set("*?@") & set(images.split_brackets(str(name))[0])
        out.extend([str(name).strip()] if plain else found)
    return out


def _fill(template: str, image: str, section: str, amp: str, column: int) -> str:
    """strmac's $I, $S and $A, and what printf makes of the text around them: the escapes,
    %nt to go to a column, %nw for blanks and %% for the sign."""
    import re

    codes = {"n": "\n", "t": "\t", "\\": "\\", '"': '"', "r": "\r"}
    out = ""
    for piece in re.findall(r"\$[ISA]|\\.|%\d*[tw]|%%|.", template, re.S):
        if piece in ("$I", "$S", "$A"):
            out += {"$I": image, "$S": section, "$A": amp}[piece]
        elif len(piece) == 2 and piece[0] == "\\":
            out += codes.get(piece[1], piece[1])
        elif piece == "%%":
            out += "%"
        elif len(piece) > 1 and piece[0] == "%":
            count = int(piece[1:-1] or 1)
            line = (" " * column + out).rpartition("\n")[2]
            out += " " * (count if piece[-1] == "w" else max(0, count - 1 - len(line)))
        else:
            out += piece
    return out


@register
class Quadsections(Task[QuadsectionsParams]):
    """IRAF's quadsections: the section of an image that each amplifier read."""

    name = "quadsections"
    package = "quadred"
    description = "Write the sections of an image that each amplifier read."
    Params = QuadsectionsParams

    def plan(self, params: QuadsectionsParams) -> list[Step]:
        return [Step("sections", f"{params.window} of {', '.join(params.images)}"
                     + (f", inside {params.section}" if params.section else ""),
                     why=WHY["reflect" if params.window in ("reflect", "duplicate")
                             else "sections"])]

    def execute(self, params: QuadsectionsParams) -> TaskResult:
        template = params.template or "$I$S\\n"
        inst, text, rows, empty = _inst(params.instrument), "", [], []
        for name in _expand(params.images):
            found = _sections(name, params.window, params.section, params, inst)
            if not found:
                empty.append(name)
            for image, amp, box in found:
                rows.append({"image": image, "amplifier": amp, "section": box})
                text += _fill(template, image, box, amp, len(text.rpartition("\n")[2]))
            if text and not text.endswith("\n"):
                text += "\n"
        warnings = []
        if empty:
            warnings.append(advice.warn(
                f"{', '.join(empty[:4])}{'...' if len(empty) > 4 else ''}: no {params.window} "
                "in the place asked for.",
                "a trimmed image has no overscan left; and a section is counted in the pixels "
                "of the whole image."))
        return TaskResult(data={"sections": rows}, stdout=text.split("\n")[:-1],
                          warnings=warnings, steps=self.plan(params))


# ---------------------------------------------------------- gainmeasure

class GainmeasureParams(TaskParams):
    flat1: str = Field(..., description="A well exposed flat, raw.",
                       json_schema_extra=_POSITIONAL)
    flat2: str = Field(..., description="Another with the same light.",
                       json_schema_extra=_POSITIONAL)
    zero1: str = Field(..., description="A zero, raw.", json_schema_extra=_POSITIONAL)
    zero2: str = Field(..., description="Another.", json_schema_extra=_POSITIONAL)
    section: str = Field("", description="Where to measure, in the part of the first "
                                         "amplifier; the same place, turned about, is taken "
                                         "for the others. Leave bad pixels and steep light "
                                         "out of it.", json_schema_extra=_POSITIONAL)
    print_headers: bool = Field(True, description="Write what each column is.")
    instrument: str | None = _InPackage.model_fields["instrument"]


def _spread(values) -> tuple[np.float32, np.float32]:
    """aavgr: mean and sigma, in real, of sums in double taken one value at a time."""
    v = np.asarray(values, np.float32).ravel().astype(np.float64)
    total = np.add.accumulate(v)[-1]
    if v.size < 2:
        return np.float32(total), np.float32(0.0)
    rest = (np.add.accumulate(v * v)[-1] - (total / v.size) * total) / (v.size - 1)
    return np.float32(total / v.size), np.float32(np.sqrt(max(rest, 0.0)))


@register
class Gainmeasure(Task[GainmeasureParams]):
    """IRAF's gainmeasure: findgain for each amplifier of one image."""

    name = "gainmeasure"
    package = "quadred"
    description = "Gain and read noise of each amplifier, from two flats and two zeros."
    Params = GainmeasureParams

    def plan(self, params: GainmeasureParams) -> list[Step]:
        return [Step("measure", f"{params.flat1} - {params.flat2} against {params.zero1} - "
                                f"{params.zero2}, in {params.section or 'all of the data'}",
                     why=WHY["gain"]),
                Step("reflect", "the same place of each amplifier", why=WHY["reflect"])]

    def execute(self, params: GainmeasureParams) -> TaskResult:
        from ..core import images, iraffmt

        names = (params.flat1, params.flat2, params.zero1, params.zero2)
        planes = [np.asarray(images.read(name)[0], np.float32) for name in names]
        for name, plane in zip(names, planes, strict=True):
            if plane.shape != planes[0].shape:
                advice.fail(f"{name} is not of the size of {names[0]}",
                            "give four raw images of the same detector and readout")
        geo = _geometry(_peek(names[0]), planes[0].shape, inst=_inst(params.instrument))
        rows, line = [], " "
        for amp in geo.amps:
            box = quadgeom.overlap(geo, amp, "reflect", self._place(geo, params.section))
            if box is None:
                continue
            cut = slice(box[2] - 1, box[3]), slice(box[0] - 1, box[1])
            f1, f2, z1, z2 = (plane[cut] for plane in planes)
            means = [_spread(values)[0] for values in (f1, f2, z1, z2)]
            light, noise = _spread(f1 - f2)[1], _spread(z1 - z2)[1]
            less = np.float32(light ** 2 - noise ** 2)
            gain = ron = None
            if less > 0:
                gain = np.float32(np.float32((means[0] + means[1]) - (means[2] + means[3]))
                                  / less)
                ron = np.float32(np.float32(gain * noise) / np.float32(1.41421356))
            rows.append({"amplifier": amp.name, "section": quadgeom.text(box),
                         "gain": None if gain is None else round(float(gain), 4),
                         "rdnoise": None if ron is None else round(float(ron), 4)})
            for before, value in (("   ", gain), ("", ron)):
                said = "INDEF" if value is None else iraffmt.printf(float(value), "f", 2, 6)
                line += f"{before}{said:>6s}  "
        if not rows:
            advice.fail(f"no amplifier has data in {params.section}",
                        f"the first one's is {_describe(geo, 'datasec').partition(',')[0]}")
        count = len(geo.amps)
        head = ["#" + "".join(f"         Amp{amp.name:>2s}     " for amp in geo.amps),
                "#" + "     Gain    RON   " * count, "#" + "   (e-/ADU)  (e-)  " * count]
        warnings = []
        lost = [row["amplifier"] for row in rows if row["gain"] is None]
        if lost:
            warnings.append(advice.warn(
                f"no gain for amplifier {', '.join(lost)}: the difference of the flats is no "
                "noisier than that of the zeros.",
                "give two different exposures, with thousands of counts in the flats and "
                "none saturated."))
        return TaskResult(data={"amplifiers": rows}, warnings=warnings,
                          steps=self.plan(params),
                          stdout=[*(head if params.print_headers else []), line])

    @staticmethod
    def _place(geo, wanted: str) -> str:
        return wanted or quadgeom.text(geo.amps[0].inside(geo.amps[0].data))


# ---------------------------------------------- qstatistics and qhistogram

class QstatisticsParams(_Windowed):
    images: list[str] = Field(..., description="The images. Globs, @lists and sections.",
                              json_schema_extra=_POSITIONAL)
    fields: str = Field("image,npix,mean,stddev,min,max",
                        description="Which statistics, as in imstatistics: image, npix, mean, "
                                    "midpt, mode, stddev, skew, kurtosis, min, max.")
    lower: float | None = Field(None, description="Ignore pixels below this value.")
    upper: float | None = Field(None, description="Ignore pixels above this value.")
    binwidth: float = Field(0.1, gt=0, description="Width of the bins of the histogram that "
                                                   "midpt and mode come from, in sigma.")


def _asked(params, names, inst=None):
    found = []
    for name in names:
        found.extend(_sections(name, params.window, params.section, None, inst))
    if not found:
        advice.fail(f"no {params.window} in {', '.join(names)}",
                    "a trimmed image has no overscan left; use --window datasec")
    return found


@register
class Qstatistics(Task[QstatisticsParams]):
    """IRAF's qstatistics: imstatistics of what quadsections gives."""

    name = "qstatistics"
    package = "quadred"
    description = "Statistics of the part of an image that each amplifier read."
    Params = QstatisticsParams

    def _run(self, params):
        found = _asked(params, _expand(params.images), _inst())
        from ..core.registry import get_task

        task = get_task("imstatistics")
        given = {name: getattr(params, name) for name in ("fields", "lower", "upper",
                                                          "binwidth")}
        return task, {"input": [image + box for image, _, box in found], **given}

    def plan(self, params: QstatisticsParams) -> list[Step]:
        task, given = self._run(params)
        return [Step("sections", f"{params.window}: {', '.join(given['input'])}",
                     why=WHY["sections"]), *task.plan(task.Params(**given))]

    def execute(self, params: QstatisticsParams) -> TaskResult:
        task, given = self._run(params)
        result = task.execute(task.Params(**given))
        result.steps = self.plan(params)
        return result


class QhistogramParams(_Windowed):
    image: str = Field(..., description="The image.", json_schema_extra=_POSITIONAL)
    z1: float | None = Field(None, description="Lowest value. Left out, each amplifier's "
                                               "minimum.")
    z2: float | None = Field(None, description="Highest value. Left out, the maximum.")
    binwidth: float | None = Field(None, gt=0, description="Width of a bin; when given it "
                                                           "sets how many there are.")
    nbins: int = Field(512, ge=1, description="How many bins, without --binwidth.")
    autoscale: bool = Field(True, description="In integer images, a whole number of values "
                                              "in each bin.")
    top_closed: bool = Field(False, description="Count the pixels equal to z2 in the last "
                                                "bin.")
    hist_type: Literal["normal", "cumulative", "difference", "second_difference"] = Field(
        "normal", description="The histogram, its running sum, or its first or second "
                              "difference.")
    listout: bool = Field(False, description="Write the bins in place of the graphs.")
    plot_type: Literal["line", "box"] = Field(
        "line", description="Join the middles of the bins, or draw each as a step.")
    logy: bool = Field(True, description="The logarithm of the counts.")
    device: str = Field("stdgraph", description="stdgraph is the window, or an SVG file "
                                                "where there is no screen; a name ending in "
                                                ".svg writes there.")
    plotfile: str = Field("", description="Write the page to this SVG file.")


class _Looking:
    """What page_panel wants of a page that is only looked at."""

    def __init__(self, page) -> None:
        self.page, self.done, self.said = page, False, ""

    def key(self, key, *_) -> None:
        self.done = key == "q"


@register
class Qhistogram(Task[QhistogramParams]):
    """IRAF's qhistogram: the histogram of each amplifier's part, on one page."""

    name = "qhistogram"
    package = "quadred"
    description = "Histograms of the parts of an image that each amplifier read."
    Params = QhistogramParams

    def plan(self, params: QhistogramParams) -> list[Step]:
        found = _asked(params, [params.image], _inst())
        return [Step("histogram", ", ".join(f"{amp} {box}" for _, amp, box in found)
                     + f": {params.hist_type}", why=WHY["histogram"])]

    def execute(self, params: QhistogramParams) -> TaskResult:
        from ..core import examine, images, iraffmt
        from ..core.histogram import histogram

        found = _asked(params, [params.image], _inst())
        made, lines, rows = [], [params.image], []
        for image, amp, box in found:
            data, header = images.read(image + box)
            integer = examine.native(data, header) is not data
            one = histogram(data, integer, params.z1, params.z2, params.binwidth,
                            params.nbins, params.autoscale, params.top_closed,
                            params.hist_type)
            if one is None:
                advice.fail(f"amplifier {amp} has no data range in {box}",
                            "every pixel there has the same value; give --z1 and --z2 "
                            "around it")
            made.append((amp, box, one))
            lines += [f"\tAmp{amp}: section={box}", ""]
            lines += [f"{iraffmt.g(float(c))} {int(n)}"
                      for c, n in zip(one[0], one[1], strict=True)]
            rows.append({"amplifier": amp, "section": box, "z1": float(one[2]),
                         "z2": float(one[3]), "nbins": int(one[4]), "width": float(one[5])})
        steps = self.plan(params)
        if params.listout:
            return TaskResult(data={"histograms": rows}, stdout=lines, steps=steps)
        geo = _geometry(_peek(found[0][0]), _size(found[0][0]))
        return TaskResult(data={"histograms": rows}, steps=steps,
                          outputs=self._show(params, self._page(params, geo, made)))

    @staticmethod
    def _page(params, geo, made):
        """A graph for each amplifier, where it is on the chip."""
        from ..core.gpage import Page

        page = Page()
        page.text(0.5, 0.985, f"{params.image}: {params.hist_type.replace('_', ' ')} "
                              "histogram of each amplifier", (0.5, 0.5), page=True)
        places = {amp.name: (k % geo.nampsx, k // geo.nampsx)
                  for k, amp in enumerate(geo.amps)}
        wide, high = 1 / geo.nampsx, 0.96 / geo.nampsy
        for number, (amp, box, (centres, counts, z1, z2, nbins, width)) in enumerate(made, 1):
            column, row = places[amp]
            page.graph(number)
            y = np.asarray(counts, float)
            logs = params.logy and (y >= 0).all()
            if logs:
                y = np.log10(np.maximum(y, 0.5))
            x = np.asarray(centres, float)
            if params.plot_type == "box":
                edges = float(z1) + float(width) * np.arange(int(nbins) + 1)
                x, y = np.repeat(edges, 2)[1:-1], np.repeat(y, 2)
            top = float(y.max()) if y.size else 1.0
            low = min(0.0, float(y.min())) if y.size else 0.0
            page.view(column * wide + 0.09, (column + 1) * wide - 0.02,
                      row * high + 0.075, (row + 1) * high - 0.045)
            page.window(float(z1), float(z2), low, top + 0.05 * (top - low or 1.0))
            page.axes(f"Amp{amp} {box}", "value", "log10 count" if logs else "count")
            page.line(x, y)
        return page

    def _show(self, params, page) -> list[Path]:
        from ..core import display, output

        device = params.device.strip()
        if device not in ("", "stdgraph") and not device.endswith(".svg"):
            advice.fail(f"no graphics device '{device}'",
                        "use stdgraph (the window, or a file without a screen) or a name "
                        "ending in .svg")
        if params.plotfile.strip():
            name = params.plotfile.strip()
            return [page.write(name if name.endswith(".svg") else f"{name}.svg")]
        if device.endswith(".svg"):
            return [page.write(device)]
        if display._autodetect() == "native":
            from ..viewer import page_panel

            page_panel.run(_Looking(page), [("q", "close")], self.name)
            return []
        return [page.write(output.directory(self.name) / f"{self.name}.svg")]


# ------------------------------------------------------------ the combines

class QuadCombineParams(CcdCombineParams):
    """ccdred's combine, with quadproc for --process."""

    process: bool = Field(
        False, description="Run quadproc over the inputs first, in place, with its own "
                           "parameters (the project's), as IRAF's process=yes does. Off "
                           "unless asked: it rewrites the inputs.")


Qzerocombine = _make_preset(
    "qzerocombine", "Combine zeros read out by several amplifiers. Preset of imcombine.",
    {"combine": "average", "reject": "minmax", "nlow": 0, "nhigh": 1, "ccdtype": "zero"},
    "quadred", "quadproc", QuadCombineParams)
Qdarkcombine = _make_preset(
    "qdarkcombine", "Combine darks read out by several amplifiers, scaled by exposure time. "
                    "Preset of imcombine.",
    {"combine": "average", "reject": "avsigclip", "scale": "exposure", "ccdtype": "dark"},
    "quadred", "quadproc", QuadCombineParams)
Qflatcombine = _make_preset(
    "qflatcombine", "Combine flats read out by several amplifiers, one for each filter. "
                    "Preset of imcombine.",
    {"combine": "average", "reject": "avsigclip", "scale": "mode", "blank": 1.0,
     "ccdtype": "flat", "subsets": True},
    "quadred", "quadproc", QuadCombineParams)
