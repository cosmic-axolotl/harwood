"""imred.specred.dofibers: a multifibre night, from the frames to spectra without the sky.
And its versions for one spectrograph: dohydra, doargus and do3fiber.

IRAF's proc, fibresponse, arcrefs, doarcs and doalign (noao/imred/src/fibers) over harwood's
own tasks, on copies of the frames, as doslit does; see there for what is not IRAF's."""

from __future__ import annotations

import shutil
import tempfile
from copy import copy
from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult
from .doslit import OUTSIDE, SPLINES, Doslit, _bare, _digest, _Run

WHY = {
    "apertures": "Where each fibre falls on the detector, found on one bright frame and used "
                 "for all: the fibres do not move, and a faint object's own light would not "
                 "show where they are.",
    "response": "How much light each fibre lets through, and how each pixel along it answers: "
                "the flat's spectra over their common shape, brought to a mean of 1.",
    "solution": "The first arc gives the wavelength of each pixel of every fibre: the lines "
                "are identified in the middle one and found again in the others.",
    "extract": "The light of each fibre summed across its width at each wavelength, and "
               "divided by the response.",
    "arcs": "The arcs before and after each exposure, with their lines found again, and the "
            "solution interpolated to its time.",
    "align": "The sky's own lines, in the same exposure as the objects, say how much the "
             "wavelengths moved since the arc.",
    "sky": "The fibres that were on empty sky, combined, taken off the others.",
}


class DofibersParams(TaskParams):
    objects: str = Field(..., description="Frames of the objects, with the bias and the bad "
                                          "pixels done. Commas, globs and @lists expand; arcs "
                                          "among them (IMAGETYP comp) are taken as arcs.",
                         json_schema_extra={"positional": True})
    apref: str = Field("", description="The frame the fibres are found on: bright in every "
                                       "one. Empty: the flat.")
    flat: str = Field("", description="The flat, a lamp through the fibres.")
    throughput: str = Field("", description="What lit every fibre alike, such as the twilight "
                                            "sky; or a text file with an aperture and its "
                                            "throughput on each line.")
    arcs1: str = Field("", description="Frames of the arcs. The first gives the solution the "
                                       "others start from.")
    arcs2: str = Field("", description="Arcs of another lamp that only say how far the "
                                       "wavelengths moved.")
    arctable: str = Field("", description="A file that says which arcs go with which object, "
                                          "'object arc1,arc2' on each line. Empty: by time.")
    readnoise: str = Field("0.", description="Read noise in electrons, or its keyword.")
    gain: str = Field("1.", description="Electrons per count, or its keyword.")
    datamax: float | None = Field(None, description="Counts above this are cosmic rays or "
                                                    "saturated, with --clean.")
    fibers: int = Field(97, ge=1, description="Number of fibres.")
    width: float = Field(12.0, gt=0, description="Width of a fibre's profile, in pixels.")
    minsep: float = Field(8.0, ge=1, description="Least separation between fibres, in pixels.")
    maxsep: float = Field(15.0, ge=1, description="Greatest: in a wider gap a fibre is "
                                                  "missing, and its number is passed over.")
    apidtable: str = Field("", description="What each fibre is, 'number beam title' on each "
                                           "line: beam 0 for the sky, 1 for an object.")
    crval: float | None = Field(None, description="Approximate wavelength at the middle.")
    cdelt: float | None = Field(None, description="Approximate wavelength step of a pixel.")
    objaps: str = Field("", description="Apertures of the objects (1,3-5). Empty: all.")
    skyaps: str = Field("", description="Apertures of the sky.")
    arcaps: str = Field("", description="Apertures lit by the arc lamp during the exposures.")
    objbeams: str = Field("0,1", description="Beams of the objects.")
    skybeams: str = Field("0", description="Beams of the sky.")
    arcbeams: str = Field("", description="Beams of the arc lamp.")
    fitflat: bool = Field(True, description="Take the lamp's own colours out of the flat?")
    clean: bool = Field(True, description="Detect and replace cosmic rays and bad pixels?")
    dispcor: bool = Field(True, description="Put wavelengths on the spectra?")
    skyalign: bool = Field(False, description="Correct the wavelengths with the sky's lines?")
    savearcs: bool = Field(True, description="Keep the arc fibres in the spectra?")
    skysubtract: bool = Field(True, description="Subtract the sky?")
    skyedit: bool = Field(False, description="See the sky spectra first, and take away the "
                                             "bad ones, in the specplot window?")
    saveskys: bool = Field(True, description="Keep the sky, as sky<name>?")
    interactive: bool = Field(False, description="Look at every step: the apertures, their "
                                                 "traces, the flat's fit and the arc's lines, "
                                                 "each in its window.")
    redo: bool = Field(False, description="Do everything again, apertures and lines too.")
    observatory: str = Field("", description="For the airmass. Empty: OBSERVAT, or the "
                                             "project's.")
    # params: apertures and extraction
    line: int | None = Field(None, description="Line the profile is taken at. Empty: the "
                                               "middle.")
    nsum: int = Field(10, description="Lines summed for it (negative: their median).")
    order: Literal["increasing", "decreasing"] = Field(
        "decreasing", description="Which way the fibres are numbered across the frame.")
    lower: float = Field(-5.0, description="An aperture's lower limit, from its centre.")
    upper: float = Field(5.0, description="Its upper limit.")
    ylevel: float = Field(0.05, description="The fraction of the peak the limits go down to.")
    t_step: int = Field(10, ge=1, description="Lines between traced points.")
    t_function: SPLINES = Field("spline3", description="The trace's function.")
    t_order: int = Field(3, ge=1, description="Its order.")
    t_niterate: int = Field(1, ge=0, description="Its rejection passes.")
    t_low: float = Field(3.0, ge=0, description="Rejected below, in sigmas.")
    t_high: float = Field(3.0, ge=0, description="Rejected above, in sigmas.")
    weights: Literal["none", "variance"] = Field("none", description="Plain sum, or optimal "
                                                                     "extraction.")
    pfit: Literal["fit1d", "fit2d"] = Field("fit1d", description="How the profile is fitted "
                                                                 "for it.")
    lsigma: float = Field(3.0, ge=0, description="With --clean, rejected below, in sigmas.")
    usigma: float = Field(3.0, ge=0, description="With --clean, rejected above.")
    nsubaps: int = Field(1, ge=1, description="Parts each fibre is cut into across its width, "
                                              "each with wavelengths of its own, and then "
                                              "summed.")
    f_function: SPLINES = Field("spline3", description="The function of the flat's shape.")
    f_order: int = Field(10, ge=1, description="Its order.")
    # params: arcs
    threshold: float = Field(10.0, ge=0, description="Least height of an arc line, in counts.")
    coordlist: str = Field("linelists$idhenear.dat", description="The arc's line list.")
    match: float = Field(-3.0, description="How near a line of the list has to be (negative: "
                                           "in pixels).")
    fwidth: float = Field(4.0, gt=0, description="Width of the arc lines, in pixels.")
    cradius: float = Field(10.0, gt=0, description="How far a line is looked for, in pixels.")
    i_function: SPLINES = Field("spline3", description="The dispersion function.")
    i_order: int = Field(3, ge=1, description="Its order.")
    i_niterate: int = Field(2, ge=0, description="Its rejection passes.")
    i_low: float = Field(3.0, ge=0, description="Rejected below, in sigmas.")
    i_high: float = Field(3.0, ge=0, description="Rejected above, in sigmas.")
    refit: bool = Field(True, description="Fit the function again for each arc, and not only "
                                          "shift it?")
    addfeatures: bool = Field(False, description="Look for more lines in each arc?")
    select: str = Field("interp", description="How arcs are chosen: interp, nearest, "
                                              "preceding, following, average, match.")
    sort: str = Field("jd", description="The keyword they are ordered by.")
    group: str = Field("ljd", description="The keyword an arc and an object must share.")
    time: bool = Field(False, description="Is the sort keyword an hour?")
    timewrap: float = Field(17.0, ge=0, le=24, description="The hour a night begins, for "
                                                           "--time.")
    linearize: bool = Field(True, description="Resample to even steps of wavelength?")
    log: bool = Field(False, description="Even in log wavelength?")
    flux: bool = Field(True, description="Conserve the counts when resampling?")
    combine: Literal["average", "median"] = Field("average", description="How the sky spectra "
                                                                         "are combined.")
    reject: Literal["none", "minmax", "avsigclip"] = Field(
        "avsigclip", description="What is left out of them at each wavelength.")
    scale: Literal["none", "mode", "median", "mean"] = Field(
        "none", description="Bring them to the same level first, by this.")
    database: Path = Field(Path("."), description="Reduction directory: the spectra go there, "
                                                  "beside database/.")


SKY = {"objaps", "skyaps", "objbeams", "skybeams", "skysubtract", "skyedit", "saveskys",
       "combine", "reject", "scale"}
#: What the arc's solution does not depend on.
LATER = SKY | {"arcaps", "arcbeams", "savearcs", "skyalign", "clean", "datamax", "lsigma",
               "usigma", "select", "sort", "group", "time", "timewrap", "arctable"}


class _All(DofibersParams):
    """Every parameter of IRAF's proc; each task has some of them, and sets the others."""

    arcreplace: str = ""
    recenter: bool = False
    edit: bool = False
    radius: float | None = None


#: Those dofibers does not have: at these values they are not part of what a spectrum is made
#: from.
ALONE = {"arcreplace": "", "recenter": False, "edit": False, "radius": None}


class _Fibres(_Run):
    """One dofibers."""

    p: _All

    def __init__(self, params, folder: Path) -> None:
        super().__init__(params, folder)
        self.second = self.replacements()
        self.response: Path | None = None       # its copy in the folder
        self.apref = self.first = self.shift = ""
        self.solved: set[str] = set()           # the arcs done in this run

    def settings(self, without=OUTSIDE) -> dict:
        return {k: v for k, v in super().settings(without).items()
                if k != "edit" and (k not in ALONE or v != ALONE[k])}

    def replacements(self) -> dict[str, list[tuple[str, str]]]:
        """arcreplace: for an arc, the other exposures and the fibres taken from each."""
        table = self.p.arcreplace.strip()
        if not table:
            return {}
        if not Path(table).is_file():
            advice.fail(f"{table} not found", "check the name", FileNotFoundError)
        found: dict[str, list[tuple[str, str]]] = {}
        for line in Path(table).read_text(encoding="utf-8").splitlines():
            words = line.split(None, 2)
            if not words or words[0].startswith("#"):
                continue
            if len(words) < 3:
                advice.fail(f"{table}: {line}", "write an arc, the arc that replaces some of "
                                                "its fibres, and which: arc1 arc2 1,7,9")
            found.setdefault(_bare(words[0]), []).append((self.frame(words[1]), words[2]))
        return found

    # -- extraction
    def extraction(self) -> dict:
        p = self.p
        return dict(
            line=p.line, nsum=p.nsum, lower=p.lower, upper=p.upper, b_function="legendre",
            b_order=1, b_sample="-10:-6,6:10", b_naverage=-3, b_niterate=0, width=p.width,
            radius=p.radius or p.minsep, threshold=10.0, nfind=p.fibers,
            minsep=p.minsep, maxsep=p.maxsep, apidtable=p.apidtable, order=p.order,
            ylevel=p.ylevel, peak=True, bkg=True,
            t_nsum=p.nsum, t_step=p.t_step, t_nlost=3, t_function=p.t_function,
            t_order=p.t_order, t_niterate=p.t_niterate, t_low_reject=p.t_low,
            t_high_reject=p.t_high, background="none", weights=p.weights, pfit=p.pfit,
            polysep=0.95, polyorder=10, readnoise=p.readnoise, gain=p.gain, lsigma=p.lsigma,
            usigma=p.usigma, clean=p.clean, recenter=False, resize=False, edit=False,
            trace=False, fittrace=False, database=self.home)

    def fibres(self, name: str, output: Path, divide: bool = True, **changes) -> None:
        """A frame's spectra: each fibre labelled, and divided by the response."""
        output.unlink(missing_ok=True)
        self.extract(name, output, "" if changes.get("edit") and self.reviewed(name)
                     else self.apref, keep=changes.get("edit", False), **changes)
        table = self.p.apidtable.strip()
        if table:
            self.label(output, table)
        if divide and self.response is not None:
            self.divide(output)

    def moved_apertures(self, name: str) -> dict:
        """recenter and edit: how one frame's apertures differ from the reference's."""
        return {"recenter": True} if self.p.recenter and name != self.apref else {}

    def lamp(self, arc: str, output: Path) -> None:
        """An arc's spectra, some of its fibres from another exposure."""
        plain = dict(clean=False, weights="none", nsubaps=self.p.nsubaps)
        self.fibres(arc, output, **plain)
        if arc not in self.second:
            return
        from astropy.io import fits

        from ..core import ranges, spectrum

        spectra = {a.number: a for a in spectrum.read(output)}
        for other, numbers in self.second[arc]:
            self.say(f"Extract arc spectrum {other}")
            work = self.folder / f"{other}.second.fits"
            self.fibres(other, work, **plain)
            wanted = ranges.parse(numbers)
            taken = {a.number: a for a in spectrum.read(work) if a.number % 1000 in wanted}
            if not taken:
                advice.fail(f"{other} has none of the fibres {numbers}",
                            f"check {self.p.arcreplace}")
            spectra |= taken
        spectrum.write(output, [spectra[n] for n in spectra], header=fits.getheader(output),
                       source=output.name)

    def label(self, path: Path, table: str) -> None:
        """sapertures: the beams and titles as the table has them now."""
        from astropy.io import fits

        from ..core import apids, spectrum

        rows = {row.ap: row for row in apids.read(table)}
        apertures = spectrum.read(path)
        for aperture in apertures:
            row = rows.get(aperture.number % 1000 if self.p.nsubaps > 1 else aperture.number)
            if row is not None:
                aperture.beam = row.beam
                aperture.title = row.title or aperture.title
        spectrum.write(path, apertures, header=fits.getheader(path), source=path.name)

    def divide(self, path: Path) -> None:
        """The spectra over the response of the fibre each came through."""
        from astropy.io import fits

        from ..core import spectrum

        divisor = self.response
        if self.p.nsubaps > 1:              # the same response for each part of a fibre
            whole = {a.number: a for a in spectrum.read(divisor)}
            parts = []
            for aperture in spectrum.read(path):
                part = whole[aperture.number % 1000]
                parts.append(spectrum.Aperture(aperture.number, part.centre, part.low,
                                               part.high, pixel=part.pixel, flux=part.flux))
            divisor = path.with_name("parts.fits")
            spectrum.write(divisor, parts, header=fits.getheader(path), source=path.name)
        self.ratio(path, divisor)

    def join(self, path: Path) -> None:
        """nsubaps: the parts of each fibre, now in wavelength, summed."""
        if self.p.nsubaps < 2:
            return
        from astropy.io import fits

        from ..core import spectrum

        whole: dict[int, spectrum.Aperture] = {}
        for part in spectrum.read(path):
            number = part.number % 1000
            if number not in whole:
                part.number = number
                whole[number] = part
                continue
            sum_ = whole[number]
            for band in ("flux", "raw", "sky"):
                if getattr(sum_, band) is not None:
                    setattr(sum_, band, getattr(sum_, band) + getattr(part, band))
            if sum_.error is not None:
                sum_.error = (sum_.error ** 2 + part.error ** 2) ** 0.5
            if sum_.dq is not None:
                sum_.dq = sum_.dq | part.dq
            sum_.low, sum_.high = min(sum_.low, part.low), max(sum_.high, part.high)
        spectrum.write(path, list(whole.values()), header=fits.getheader(path),
                       source=path.name)

    def others(self, arcs: list[str]) -> list:
        """What arcreplace adds to what a spectrum depends on."""
        return [[numbers, self.frames[other]]
                for arc in arcs for other, numbers in self.second.get(arc, [])]

    def own(self, name: str) -> dict:
        """The changes of an object's extraction: its apertures, moved, reviewed or both."""
        if not self.p.edit or name == self.apref:
            return self.moved_apertures(name)
        return {"edit": True} if self.reviewed(name) else \
            self.moved_apertures(name) | {"edit": True}

    def reviewed(self, name: str) -> bool:
        """Has the object apertures of its own, from an earlier review?"""
        return self.p.edit and name != self.apref and not self.p.redo and \
            self.record("ap", name).exists()

    # -- the steps
    def reference(self) -> None:
        """The apertures of the reference frame."""
        name = self.apref
        if self.record("ap", name).exists() and not self.p.redo:
            return
        self.record("ap", name).unlink(missing_ok=True)
        self.say(f"Set reference apertures for {name}")
        result = self.task("apall", **self.extraction() | dict(
            input=str(self.copy(self.frames[name])), output=str(self.folder / "none.fits"),
            find=True, trace=True, extract=False, resize=True, edit=self.p.interactive,
            fittrace=self.p.interactive))
        found = int(result.data["apertures"])
        if found != self.p.fibers:
            self.warnings.append(advice.warn(
                f"{found} fibres were found on {name}, and --fibers is {self.p.fibers}",
                "check their numbers against the frame (apedit shows them), and --minsep, "
                "--maxsep and --fibers"))
        self.written.append(self.record("ap", name))

    def respond(self, flat: str, through: str) -> str:
        """fibresponse; its key."""
        p = self.p
        image = through in self.frames
        given = Path(p.throughput) if through and not image else ""
        if not flat and not through:
            return ""
        used = [n for n in (flat, through) if n and (n == flat or image)]
        name = f"{flat}{through if image else _bare(p.throughput)}norm.ms"
        output = self.home / f"{name}.fits"
        key = _digest([_digest(self.frames[n]) for n in used], given,
                      self.content("ap", self.apref),
                      self.settings(OUTSIDE | LATER - {"clean", "lsigma", "usigma"}
                                    | {"crval", "cdelt"}))
        self.response = self.folder / output.name
        if not p.redo and self.card(output, "HRWDKEY") == key:
            shutil.copyfile(output, self.response)
            self.kept.append(name)
            return key
        self.say(f"Create response function {name}")
        spectra = {}
        for frame in used or [self.apref]:
            spectra[frame] = self.folder / f"{frame}.resp.fits"
            self.fibres(frame, spectra[frame], divide=False,
                        **(self.moved_apertures(frame) if used else {"clean": False}))
        result = self.task(
            "msresp1d", flat=str(spectra[flat]) if flat else "",
            throughput=str(spectra[through]) if image else str(given),
            apreference="" if flat or image else str(spectra[self.apref]),
            response=str(self.response), fitflat=p.fitflat, interactive=p.interactive,
            function=p.f_function, order=p.f_order, database=self.home)
        self.text += [line for line in result.data["text"] if self.here not in line]
        self.history(used[0] if used else self.apref, self.response)
        self.mark(self.response, HRWDKEY=key)
        shutil.copyfile(self.response, output)
        self.made.append(name)
        self.written.append(output)
        return key

    def solve(self, response: str) -> None:
        """arcrefs: the solution of every fibre, and the wavelengths everything goes to."""
        arc = self.first
        output, name = self.output(arc), f"{arc}.ms"
        made = _digest(self.frames[arc], self.content("ap", self.apref), response,
                       self.settings(OUTSIDE | LATER), *self.others([arc]))
        before = self.card(output, "HRWDKEY")
        known = self.record("id", name).exists()
        work = self.folder / f"{name}.fits"
        self.lamp(arc, work)
        self.solved.add(arc)
        if before == made and known and not self.p.redo and \
                self.card(output, "HRWDSOL") == _digest(self.content("id", name)):
            self.kept.append(arc)
            return
        self.say(f"Extract arc reference image {arc}")
        if not known or self.p.redo or before not in (None, made):
            self.say(f"Determine dispersion solution for {arc}")
            self.record("id", name).unlink(missing_ok=True)
            self.identify(work)
            if self.p.fibers > 1 or self.p.nsubaps > 1:
                self.say(f"Reidentify the other fibres of {arc}")
                self.follow(work, "", newaps=False, override=True)
        else:
            self.say(f"Use the dispersion solutions of database/id{name}")
        self.correct(arc, work, output, samedisp=True)
        self.history(arc, output)
        self.mark(output, DISPCOR=0, HRWDKEY=made, HRWDSOL=_digest(self.content("id", name)))
        self.made.append(arc)
        self.written += [output, self.record("id", name)]

    def follow(self, reference: Path, images, **changes) -> None:
        """reidentify, with the lines it says."""
        p = self.p
        result = self.task("reidentify", **dict(
            reference=str(reference), images=str(images),
            interactive="yes" if p.interactive and changes.get("refit", True) else "no",
            section="middle line", shift="0.", step=1, nsum=1, cradius=p.cradius,
            threshold=p.threshold, nlost=100, refit=p.refit, trace=False,
            addfeatures=p.addfeatures, coordlist=p.coordlist, match=p.match, maxfeatures=50,
            minsep=2.0, database=self.home, logfiles="") | changes)
        self.text += [line for line in result.data["text"] if " - Ap " in line]

    def correct(self, name: str, work: Path, output: Path, **changes) -> None:
        """dispcor, and the parts of each fibre summed."""
        p = self.p
        if name == self.first and "samedisp" in changes:
            self.mark(work, REFSPEC1=f"{name}.ms")
        self.say(f"Dispersion correct {name}")
        done = work.with_name("corrected.fits")
        result = self.task("dispcor", **dict(
            input=str(work), output=done, linearize=p.linearize, log=p.log, flux=p.flux,
            ignoreaps=False, database=self.home, check=False) | changes)
        for line in result.data["text"]:
            self.say(line.replace("corrected: ap", f"{name}.ms: ap"))
        self.join(done)
        shutil.move(done, output)

    def grid(self) -> str:
        """The first arc, whose wavelengths everything is put at: with nsubaps, under each
        part's number too."""
        path = self.output(self.first)
        if self.p.nsubaps < 2:
            return str(path)
        from dataclasses import replace

        from astropy.io import fits

        from ..core import spectrum

        table = self.folder / "grid.fits"
        if not table.exists():
            whole = spectrum.read(path)
            spectrum.write(table, [replace(a, number=a.number + 1000 * k) for a in whole
                                   for k in range(self.p.nsubaps)],
                           header=fits.getheader(path), source=path.name)
        return str(table)

    def lines(self, spectra: Path, keys: list[str], answers=(), section="middle line",
              look: bool = False) -> None:
        """identify with these keys; with `look`, then in its window when interactive."""
        p = self.p
        common = dict(image=str(spectra), section=section, coordlist="", nsum=1,
                      match=p.match, maxfeatures=50, fwidth=p.fwidth, cradius=p.cradius,
                      threshold=p.threshold, minsep=2.0, function=p.i_function,
                      order=p.i_order, niterate=p.i_niterate, low_reject=p.i_low,
                      high_reject=p.i_high, database=self.home)
        cursor, replies = self.folder / "keys", self.folder / "answers"
        cursor.write_text("\n".join([*keys, "0 0 1 q"]) + "\n", encoding="utf-8")
        replies.write_text("\n".join([*answers, *["yes"] * 4]) + "\n", encoding="utf-8")
        self.task("identify", gcommands=str(cursor), answers=str(replies), **common)
        if look and p.interactive:
            self.task("identify", interactive=True, **common)

    def moved(self, arc: str) -> None:
        """arcrefs's shift arc: its lines in the middle fibre get the wavelengths the first
        arc's solution has there. They are marked at the same wavelengths in every fibre, and
        that fibre's solution moved to them."""
        from ..core import database, spectrum

        name = f"{arc}.ms"
        work = self.folder / f"{name}.fits"
        self.say(f"Extract arc reference image {arc}")
        self.fibres(arc, work, clean=False, weights="none", nsubaps=self.p.nsubaps)
        self.say(f"Determine dispersion solution for {arc}")
        self.record("id", name).unlink(missing_ok=True)
        start = [f"0 0 1 :read {self.first}.ms", "0 0 1 a", "0 0 1 d"]
        self.lines(work, [*start, "0 0 1 y"], look=True)
        found = database.read_all(name, self.home)[0].wavelength
        if not len(found):
            advice.fail(f"{arc}: no lines found", "lower --threshold")
        marks = [f"{float(w):.10g}" for w in found]
        for line in range(1, len(spectrum.read(work)) + 1):
            self.lines(work, [*start, *(f"{w} 1 1 m" for w in marks), "0 0 1 g"], marks,
                       section=f"line {line}")
        self.solved.add(arc)

    def wavelengths(self, name: str, work: Path, arcs: list[str], first: str) -> bool:
        """refspectra, doarcs, doalign and dispcor for one frame's spectra."""
        p = self.p
        weights = self.assign(name, arcs)
        if not weights:
            return False
        cards: dict[str, str] = {}
        for k, (arc, weight) in enumerate(weights, 1):
            if arc not in self.solved:
                self.say(f"Extract and reidentify arc spectrum {arc}")
                target = self.folder / f"{arc}.ms.fits"
                if self.shift:
                    self.fibres(arc, target, clean=False, weights="none", nsubaps=p.nsubaps)
                else:
                    self.lamp(arc, target)
                self.record("id", f"{arc}.ms").unlink(missing_ok=True)
                if self.shift:
                    self.follow(self.folder / f"{self.shift}.ms.fits", target, newaps=False,
                                refit=False, addfeatures=False)
                else:
                    self.follow(self.folder / f"{self.first}.ms.fits", target)
                self.solved.add(arc)
            cards[f"REFSPEC{k}"] = f"{arc}.ms" if len(weights) == 1 else \
                f"{arc}.ms {weight:.8g}"
            if not self.shift and (p.arcaps or p.arcbeams):
                self.inside(name, work, arc, k, cards)
        self.mark(work, **cards)
        if (p.arcaps or p.arcbeams) and not p.savearcs and not self.shift:
            self.without_arcs(work)
        if p.skyalign:
            self.align(name, work)
        self.correct(name, work, work, table=self.grid())
        self.mark(work, DISPCOR=0)
        return True

    def inside(self, name: str, work: Path, arc: str, k: int, cards: dict) -> None:
        """The arc fibres of the object's own exposure: how far their lines are from the
        arc's."""
        beside = self.beside(name, k)
        own = self.folder / f"{beside}.fits"
        own.unlink(missing_ok=True)
        self.task("scopy", input=str(work), output=str(own), apertures=self.p.arcaps,
                  beams=self.p.arcbeams, apmodulus=1000, clobber=True)
        if not own.exists():
            advice.fail(f"{name}: no arc fibres", "check --arcaps and --arcbeams")
        self.say(f"Reidentify arc fibers in {name} with respect to {arc}")
        self.record("id", beside).unlink(missing_ok=True)
        self.follow(self.folder / f"{arc}.ms.fits", own, refit=False, addfeatures=False)
        cards[f"REFSHFT{k}"] = f"{beside} interp"

    def beside(self, name: str, k: int) -> str:
        """The record of the arc fibres against the k-th arc. IRAF has one name for both, and
        the shift from the second arc is then added to the solution of the first."""
        return f"{name}arc{k}.ms"

    def without_arcs(self, work: Path) -> None:
        from astropy.io import fits

        from ..core import ranges, spectrum

        top = ranges.RNG_MAXINT
        aps, beams = (ranges.parse(t, -top, top) for t in (self.p.arcaps, self.p.arcbeams))
        left = [a for a in spectrum.read(work)
                if not (a.number % 1000 in aps
                        and (a.number if a.beam is None else a.beam) in beams)]
        spectrum.write(work, left, header=fits.getheader(work), source=work.name)

    def align(self, name: str, work: Path) -> None:
        """doalign: the sky's lines in the first object say where they are in the others."""
        align, kept = self.folder / "align.ms.fits", self.home / "align.ms.fits"
        key = self.alignment()
        common = dict(linearize=False, database=self.home, ignoreaps=False, check=False,
                      table=self.grid())
        if not align.exists() and not self.p.redo and \
                self.card(kept, "HRWDKEY") == key and self.record("id", "align.ms").exists():
            shutil.copyfile(kept, align)
        if not align.exists():
            self.say("Identify alignment features")
            self.task("dispcor", input=str(work), output=align, **common)
            self.record("id", "align.ms").unlink(missing_ok=True)
            self.lines(align, ["0 0 1 y", "0 0 1 g"], look=True)
            self.follow(align, "", newaps=False, override=True, refit=False, addfeatures=False)
            self.mark(align, HRWDKEY=key)
            shutil.copyfile(align, kept)
            self.written += [kept, self.record("id", "align.ms")]
        self.say(f"Identify alignment features in {name}")
        done = work.with_name("aligned.fits")
        self.task("dispcor", input=str(work), output=done, **common)
        done.replace(work)
        self.record("id", f"{name}.ms").unlink(missing_ok=True)
        self.follow(align, work, newaps=False, refit=False, addfeatures=False)
        self.mark(work, REFSPEC1=f"{name}.ms")      # its own solution, as id_dbwrite says
        for number in (2, 3):
            self.unmark(work, f"REFSPEC{number}", f"REFSHFT{number}")
        self.unmark(work, "REFSHFT1")

    def alignment(self) -> str:
        """What the alignment spectrum depends on, apart from the object it came from."""
        return _digest(self.content("ap", self.apref), self.content("id", f"{self.first}.ms"),
                       self.response if self.response is not None else "",
                       self.settings(OUTSIDE | SKY))

    def unmark(self, path: Path, *cards: str) -> None:
        from astropy.io import fits

        with fits.open(path, mode="update", memmap=False) as hdul:
            for card in cards:
                hdul[0].header.remove(card, ignore_missing=True)

    def subtract(self, name: str, work: Path) -> None:
        from ..core import ranges, spectrum

        p, top = self.p, ranges.RNG_MAXINT
        aps, beams = (ranges.parse(t, -top, top) for t in (p.skyaps, p.skybeams))
        there = spectrum.read(work)
        if not any(a.number in aps and (a.number if a.beam is None else a.beam) in beams
                   for a in there):
            advice.fail(f"{name}: none of its fibres is on the sky",
                        "check --skyaps, --skybeams and --apidtable: it has "
                        + ", ".join(f"{a.number} (beam {a.beam})" for a in there))
        chosen = [f"{word}={value}" for word, value in (("skyaps", p.skyaps),
                                                        ("skybeams", p.skybeams)) if value]
        self.say(f"Sky subtract {name}: {' '.join(chosen)}")
        result = self.task("skysub", input=str(work), output="", objaps=p.objaps,
                           skyaps=p.skyaps, objbeams=p.objbeams, skybeams=p.skybeams,
                           skyedit=p.skyedit, combine=p.combine, reject=p.reject,
                           scale=p.scale, saveskys=p.saveskys)
        self.text += [line.replace(self.here, "") for line in result.data.get("text", [])]
        self.mark(work, SKYSUB=True)
        if p.saveskys:
            sky = self.home / f"sky{name}.fits"
            shutil.move(work.with_name(f"sky{name}.fits"), sky)
            self.written.append(sky)


class _Night(Task):
    """What dofibers and its versions do."""

    #: What this version does not ask, and the value it has.
    fixed: dict = {}
    #: The parameter with the arcs.
    arcs = "arcs1"

    def _whole(self, params) -> _All:
        return _All(**params.model_dump() | self.fixed)

    def plan(self, params) -> list[Step]:
        p = self._whole(params)
        steps = [Step("apertures", f"{p.fibers} fibres on {p.apref or p.flat or 'the first'}",
                      why=WHY["apertures"])]
        if p.flat or p.throughput:
            steps.append(Step("response", " and ".join(n for n in (p.flat, p.throughput) if n),
                              why=WHY["response"]))
        if p.dispcor:
            steps.append(Step("solution", p.arcs1, why=WHY["solution"]))
        steps.append(Step("extract", f"{'variance' if p.clean else p.weights} weights",
                          why=WHY["extract"]))
        if p.dispcor:
            steps.append(Step("arcs", p.arctable or f"{p.select}, by {p.sort}",
                              why=WHY["arcs"]))
            if p.skyalign:
                steps.append(Step("align", "the sky's lines", why=WHY["align"]))
        if p.skysubtract:
            steps.append(Step("sky", " ".join(f"{k} {v}" for k, v in (
                ("apertures", p.skyaps), ("beams", p.skybeams)) if v), why=WHY["sky"]))
        return [*steps, Step("write", "<name>.ms.fits, a file for each")]

    def execute(self, params) -> TaskResult:
        p = self._whole(params)
        if p.skysubtract and not p.skyaps.strip() and not p.apidtable.strip():
            advice.fail("Which fibres are on the sky?",
                        "give --skyaps, or --apidtable with beam 0 for them, or "
                        "--no-skysubtract")
        p.database.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as folder:
            run = _Fibres(p, Path(folder))
            objects, arcs, _ = Doslit._sorted(p.model_copy(update={"arcs": p.arcs1}), run)
            second = {other for pairs in run.second.values() for other, _ in pairs}
            arcs = [arc for arc in arcs if arc not in second]
            single = {}
            for what, given in (("apref", p.apref), ("flat", p.flat),
                                ("throughput", p.throughput)):
                single[what] = run.frame(given, what == "throughput")
            shifts = run.several(p.arcs2)
            if not objects:
                advice.fail("No object spectra", "check the names, and their IMAGETYP")
            if p.dispcor and not arcs:
                advice.fail("No reference arcs",
                            f"give --{self.arcs}, or --no-dispcor to only extract")
            run.apref = single["apref"] or single["flat"] or objects[0]
            run.reference()
            response = run.respond(single["flat"], single["throughput"])
            if p.dispcor:
                run.first = arcs[0]
                run.solve(response)
                if shifts:
                    run.shift = shifts[0]
            else:
                arcs = []
            used = shifts if run.shift else arcs

            def key(name: str) -> str:
                aligned = run.home / "align.ms.fits"
                return _digest(run.key(name, [*arcs, *shifts]), run.content("ap", run.apref),
                               response, *run.others(arcs),
                               Path(p.apidtable) if p.apidtable.strip() else "",
                               aligned if p.dispcor and p.skyalign and aligned.exists()
                               else "")

            for name in objects:
                if run.same(name, key(name)):
                    continue
                if run.shift and run.shift not in run.solved:
                    run.moved(run.shift)
                work = run.folder / f"{name}.ms.fits"
                run.say(f"Extract object spectrum {name}")
                run.fibres(name, work, saturation=p.datamax, nsubaps=p.nsubaps,
                           **run.own(name))
                if arcs:
                    if not run.wavelengths(name, work, used, arcs[0]):
                        continue
                else:
                    run.join(work)
                if p.skysubtract:
                    run.subtract(name, work)
                run.finish(name, work, key(name))
            run.clear()
        steps = self.plan(params)
        steps[-1].measured = {"made": len(run.made), "up to date": len(run.kept)}
        if run.kept:
            run.say(f"Up to date: {', '.join(run.kept)}")
        return TaskResult(outputs=run.written, steps=steps, warnings=run.warnings,
                          data={"text": run.text},
                          history=[f"{self.name}: {', '.join(run.made) or 'nothing to do'}"])


@register
class Dofibers(_Night):
    """IRAF's dofibers, from noao/imred/specred/dofibers.cl and noao/imred/src/fibers. Checked
    against IRAF 2.18."""

    name = "dofibers"
    package = "specred"
    description = "Extract and calibrate multifibre spectra, from the frames to no sky."
    Params = DofibersParams


def _version(name: str, doc: str, without: set[str] = frozenset(), new: dict | None = None,
             **defaults) -> type[TaskParams]:
    """dofibers's parameters, less some, with other defaults and with new ones."""
    from pydantic import create_model

    fields: dict = {}
    for key, info in DofibersParams.model_fields.items():
        if key in without:
            continue
        info = copy(info)
        if key in defaults:
            info.default = defaults[key]
        fields[key] = (info.annotation, info)
    for key, (after, kind, info) in (new or {}).items():
        place = list(fields)
        k = place.index(after) + 1
        fields = {n: fields[n] for n in place[:k]} | {key: (kind, info)} | \
            {n: fields[n] for n in place[k:]}
    return create_model(name, __base__=TaskParams, __doc__=doc, __module__=__name__, **fields)


DohydraParams = _version(
    "DohydraParams", "IRAF's dohydra and the hydra package's params.",
    new={"arcreplace": ("arcs2", str, Field("", description=(
        "A file for lamps that light only some of the fibres at a time: 'arc1 arc2 1,7,9' on "
        "a line takes those fibres of arc1 from arc2.")))},
    readnoise="RDNOISE", gain="GAIN", coordlist="linelists$ctiohenear.dat")

DoargusParams = _version(
    "DoargusParams", "IRAF's doargus and the argus package's params.",
    without={"arcaps", "arcbeams", "savearcs"},
    fibers=48, width=6.0, maxsep=10.0, skyaps="2x2", objbeams="", skybeams="", lower=-3.0,
    upper=3.0, t_order=2, f_order=20, i_function="chebyshev")

Do3fiberParams = _version(
    "Do3fiberParams", "IRAF's do3fiber and the kpnocoude package's params.",
    without={"throughput", "arcs1", "arcs2", "minsep", "maxsep", "apidtable", "objaps",
             "skyaps", "objbeams", "skybeams", "arcbeams", "skyalign", "skysubtract",
             "skyedit", "saveskys", "order", "combine", "reject", "scale"},
    new={"arcs": ("flat", str, copy(DofibersParams.model_fields["arcs1"])),
         "recenter": ("fitflat", bool, Field(True, description=(
             "Move the apertures to where each object's spectra fall, all by the same?"))),
         "edit": ("recenter", bool, Field(False, description=(
             "Look at each object's apertures in the apedit window? They are kept, and used "
             "again.")))},
    readnoise="RDNOISE", gain="GAIN", fibers=3, width=6.0, arcaps="1,3", clean=False,
    savearcs=False, lower=-3.0, upper=3.0, t_order=2, f_order=20,
    coordlist="linelists$thar.dat", fwidth=3.5, cradius=4.0, i_function="legendre",
    i_niterate=3)


@register
class Dohydra(_Night):
    """IRAF's dohydra, from noao/imred/hydra/dohydra.cl. Checked against IRAF 2.18."""

    name = "dohydra"
    package = "hydra"
    description = "Extract and calibrate Hydra's fibre spectra, from the frames to no sky."
    Params = DohydraParams


@register
class Doargus(_Night):
    """IRAF's doargus, from noao/imred/argus/doargus.cl. Checked against IRAF 2.18."""

    name = "doargus"
    package = "argus"
    description = "Extract and calibrate the fibre spectra of Argus, every other one the sky."
    Params = DoargusParams


@register
class Do3fiber(_Night):
    """IRAF's do3fiber, from noao/imred/kpnocoude/do3fiber.cl. Checked against IRAF 2.18."""

    name = "do3fiber"
    package = "kpnocoude"
    description = "Extract and calibrate a star's fibre, by the lamp in the fibres beside it."
    Params = Do3fiberParams
    arcs = "arcs"
    fixed = {"apidtable": "", "skyaps": "", "skybeams": "", "skysubtract": False,
             "minsep": 1.0, "maxsep": 100000.0, "order": "increasing"}

    def _whole(self, params) -> _All:
        given = params.model_dump()
        given["arcs1"] = given.pop("arcs")
        return _All(**given | self.fixed, radius=params.width)
