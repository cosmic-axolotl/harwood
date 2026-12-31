"""imred.specred.doslit: long-slit frames to extracted, calibrated spectra in one command.

Every step is another task's -- apall, autoidentify, reidentify, refspectra, dispcor, standard,
sensfunc, calibrate -- run in the order and with the settings IRAF's scripts give them
(noao/imred/src/doslit: sproc, sarcrefs, sdoarcs and sfluxcal). Two things are not IRAF's:

- The frames are only read. IRAF writes times, airmasses and arc assignments into them; here
  that is done on copies, in a folder that is gone at the end.
- Each spectrum says what it was made from (HRWDKEY: a digest of the frames, the apertures, the
  dispersion solution and the parameters). It is made again when any of them changed, and only
  then; IRAF asks you to know, with redo and update."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult

WHY = {
    "apertures": "Where the spectrum lies on each frame, found on its profile across the slit "
                 "and followed along the dispersion. A frame that has apertures in database/ "
                 "keeps them.",
    "solution": "The first arc, extracted where the first object is, gives the wavelength of "
                "each pixel. The other arcs start from its lines.",
    "extract": "The light across the aperture is summed at each wavelength, and the sky "
               "at both sides taken off.",
    "arcs": "The arcs are extracted again in each object's own aperture, because the lines "
            "are tilted along the slit, and their lines found again. With an arc before "
            "and one after, the solution is interpolated to the time of the object.",
    "sensitivity": "The counts of the standard stars against their known fluxes: what the "
                   "telescope, the grating and the detector make of a flux at each "
                   "wavelength.",
    "calibrate": "The light the atmosphere took is put back, and the counts become a flux.",
}

SPLINES = Literal["spline3", "legendre", "chebyshev", "spline1"]


class DoslitParams(TaskParams):
    objects: str = Field(..., description="Frames of the objects, with the bias, the flat and "
                                          "the bad pixels done. Commas, globs and @lists "
                                          "expand; arcs among them (IMAGETYP comp) "
                                          "are taken as arcs.",
                         json_schema_extra={"positional": True})
    arcs: str = Field("", description="Frames of the arcs. The first gives the solution the "
                                      "others start from.")
    arctable: str = Field("", description="A file that says which arcs go with which object, "
                                          "'object arc1,arc2' on each line. Empty: by time.")
    standards: str = Field("", description="Frames of the standard stars, for --fluxcal.")
    readnoise: str = Field("rdnoise", description="Read noise in electrons, or its keyword.")
    gain: str = Field("gain", description="Electrons per count, or its keyword.")
    datamax: float | None = Field(None, description="Counts above this are cosmic rays or "
                                                    "saturated, with --clean.")
    width: float = Field(5.0, gt=0, description="Width of the spectrum across the slit, in "
                                                "pixels.")
    crval: float | None = Field(None, description="Approximate wavelength at the middle.")
    cdelt: float | None = Field(None, description="Approximate wavelength step of a pixel.")
    dispcor: bool = Field(True, description="Put wavelengths on the spectra?")
    extcor: bool = Field(False, description="Correct the atmospheric extinction?")
    fluxcal: bool = Field(False, description="Calibrate in flux, with the standards?")
    resize: bool = Field(False, description="Fit the aperture's limits to each profile?")
    clean: bool = Field(False, description="Detect and replace cosmic rays and bad pixels?")
    interactive: bool = Field(False, description="Look at every step: the apertures, their "
                                                 "traces, the arc's lines and the "
                                                 "sensitivity, each in its window.")
    redo: bool = Field(False, description="Do everything again, apertures and lines too.")
    star_name: str = Field("", description="The standards' names in the calibration "
                                           "directory, one for each. Empty: their OBJECT.")
    observatory: str = Field("", description="For the airmass. Empty: OBSERVAT, or the "
                                             "project's.")
    extinction: str = Field("onedstds$kpnoextinct.dat", description="The site's extinction "
                                                                    "curve.")
    caldir: str = Field("spec50cal", description="The standards' calibration directory.")
    # sparams: apertures and extraction
    line: int | None = Field(None, description="Line the profile is taken at. Empty: the "
                                               "middle.")
    nsum: int = Field(10, description="Lines summed for it (negative: their median).")
    lower: float = Field(-3.0, description="The aperture's lower limit, from its centre.")
    upper: float = Field(3.0, description="Its upper limit.")
    ylevel: float = Field(0.05, description="With --resize, the fraction of the peak it goes "
                                            "down to.")
    t_step: int = Field(10, ge=1, description="Lines between traced points.")
    t_function: SPLINES = Field("spline3", description="The trace's function.")
    t_order: int = Field(1, ge=1, description="Its order.")
    t_niterate: int = Field(1, ge=0, description="Its rejection passes.")
    t_low: float = Field(3.0, ge=0, description="Rejected below, in sigmas.")
    t_high: float = Field(3.0, ge=0, description="Rejected above, in sigmas.")
    weights: Literal["none", "variance"] = Field("none", description="Plain sum, or optimal "
                                                                     "extraction.")
    pfit: Literal["fit1d", "fit2d"] = Field("fit1d", description="How the profile is fitted "
                                                                 "for it.")
    lsigma: float = Field(3.0, ge=0, description="With --clean, rejected below, in sigmas.")
    usigma: float = Field(3.0, ge=0, description="With --clean, rejected above.")
    background: Literal["none", "average", "median", "minimum", "fit"] = Field(
        "fit", description="The sky, from b_sample.")
    b_function: SPLINES = Field("legendre", description="The sky's function across the slit.")
    b_order: int = Field(1, ge=1, description="Its order.")
    b_sample: str = Field("-10:-6,6:10", description="Where the sky is, from the centre.")
    b_naverage: int = Field(-100, description="Pixels averaged (negative: their median).")
    b_niterate: int = Field(1, ge=0, description="Its rejection passes.")
    b_low: float = Field(3.0, ge=0, description="Rejected below, in sigmas.")
    b_high: float = Field(3.0, ge=0, description="Rejected above, in sigmas.")
    # sparams: arcs
    threshold: float = Field(10.0, ge=0, description="Least height of an arc line, in counts.")
    coordlist: str = Field("linelists$idhenear.dat", description="The arc's line list.")
    match: float = Field(-3.0, description="How near a line of the list has to be (negative: "
                                           "in pixels).")
    fwidth: float = Field(4.0, gt=0, description="Width of the arc lines, in pixels.")
    cradius: float = Field(10.0, gt=0, description="How far a line is looked for, in pixels.")
    i_function: SPLINES = Field("spline3", description="The dispersion function.")
    i_order: int = Field(1, ge=1, description="Its order.")
    i_niterate: int = Field(1, ge=0, description="Its rejection passes.")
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
    # sparams: dispersion and flux
    linearize: bool = Field(True, description="Resample to even steps of wavelength?")
    log: bool = Field(False, description="Even in log wavelength?")
    flux: bool = Field(True, description="Conserve the counts when resampling?")
    s_function: SPLINES = Field("spline3", description="The sensitivity's function.")
    s_order: int = Field(1, ge=1, description="Its order.")
    fnu: bool = Field(False, description="Flux per hertz, not per Angstrom?")
    database: Path = Field(Path("."), description="Reduction directory: the spectra go there, "
                                                  "beside database/.")


#: Parameters that do not change what a spectrum is made of.
OUTSIDE = {"objects", "arcs", "standards", "redo", "interactive", "database"}
FLUX = {"extcor", "fluxcal", "star_name", "extinction", "caldir", "s_function", "s_order",
        "fnu"}


def _bare(path: Any) -> str:
    return re.sub(r"\.(fits|fit)$", "", Path(str(path)).name)


def _digest(*parts: Any) -> str:
    total = hashlib.sha1(usedforsecurity=False)
    for part in parts:
        if isinstance(part, Path):
            part = part.read_bytes() if part.exists() else b"-"
        elif not isinstance(part, bytes):
            part = json.dumps(part, sort_keys=True, default=str).encode()
        total.update(hashlib.sha1(part, usedforsecurity=False).digest())
    return total.hexdigest()[:16]


class _Run:
    """One doslit: the frames' copies, and what has been made."""

    ext = "ms"              #: what the spectra's names end in
    together = True         #: one sensitivity for every aperture, or one for each

    def __init__(self, params: DoslitParams, folder: Path) -> None:
        self.p, self.folder = params, folder
        self.home = Path(params.database)
        self.here = f"{folder}{os.sep}"         # said nowhere: it is gone at the end
        self.text: list[str] = []
        self.warnings: list = []
        self.written: list[Path] = []
        self.frames: dict[str, Path] = {}       # name: the frame given
        self.made: list[str] = []
        self.kept: list[str] = []

    # -- small things
    def task(self, name: str, **values) -> TaskResult:
        from ..core.registry import get_task

        task = get_task(name)
        result = task.execute(task.Params(**values))
        for warning in result.warnings:
            if getattr(warning, "level", "") != "note" and warning not in self.warnings:
                self.warnings.append(warning)
        return result

    def say(self, line: str) -> None:
        self.text.append(line.replace(self.here, "").replace(".w: ap", f".{self.ext}: ap"))

    def output(self, name: str) -> Path:
        return self.home / f"{name}.{self.ext}.fits"

    def record(self, prefix: str, name: str) -> Path:
        return self.home / "database" / f"{prefix}{name}"

    def content(self, prefix: str, name: str) -> str:
        """A database file, without the lines that say when it was written."""
        path = self.record(prefix, name)
        if not path.exists():
            return ""
        return "\n".join(line.replace(self.here, "")
                         for line in path.read_text(encoding="utf-8").splitlines()
                         if not line.startswith(("#", "created:")))

    def card(self, path: Path, key: str) -> Any:
        from astropy.io import fits

        return fits.getheader(path).get(key) if path.exists() else None

    def mark(self, path: Path, **cards) -> None:
        from astropy.io import fits

        with fits.open(path, mode="update") as hdul:
            for key, value in cards.items():
                hdul[0].header[key.replace("_", "-")] = value

    def copy(self, path: Path) -> Path:
        """The frame's copy, with its times and its airmass."""
        from astropy.io import fits

        from ..core import observatory

        name = _bare(path)
        copied = self.folder / f"{name}.fits"
        if copied.exists():
            return copied
        shutil.copyfile(path, copied)
        copied.chmod(0o600)
        header = fits.getheader(copied)
        if all(key in header for key in ("DATE-OBS", "UT", "EXPTIME")):
            common = dict(images=[str(copied)], observatory=self.p.observatory)
            self.task("setjd", hjd="", **common)
            needed = getattr(self.p, "extcor", False) or getattr(self.p, "fluxcal", False)
            known = (self.p.observatory or observatory.from_header(header)
                     or observatory.default())
            if all(key in header for key in ("RA", "DEC", "EPOCH", "ST")) and \
                    (known or (needed and "AIRMASS" not in header)):
                self.task("setairmass", **common)
        return copied

    def clear(self) -> None:
        """The working folder's name, out of what stays."""
        for path in [*(self.home / "database").glob("*"), self.home / "std"]:
            if path.is_file() and self.here in (
                    text := path.read_text(encoding="utf-8", errors="replace")):
                path.write_text(text.replace(self.here, ""), encoding="utf-8")

    def history(self, name: str, work: Path) -> None:
        """What was done, once: each step wrote the whole command and its working file."""
        from astropy.io import fits

        given = [str(line) for line in fits.getheader(self.frames[name]).get("HISTORY", [])]
        with fits.open(work, mode="update") as hdul:
            header = hdul[0].header
            lines = [str(line) for line in header.get("HISTORY", [])][len(given):]
            kept: list[str] = []
            inside = False
            for line in lines:
                inside = line.startswith("extracted from") or (inside and line[:4] == "    ")
                if not inside and line not in kept:
                    kept.append(line)
            header.remove("HISTORY", ignore_missing=True, remove_all=True)
            for line in [*given, *kept, f"extracted from {self.frames[name].name}"]:
                header.add_history(line)

    def frame(self, given: str, text: bool = False) -> str:
        """One frame's name, or none; with `text`, a text file's gives none here."""
        if not given.strip():
            return ""
        path = Path(f"{given.strip()}.fits")
        path = path if path.exists() else Path(given.strip())
        if not path.exists():
            advice.fail(f"{given} not found", "check the name", FileNotFoundError)
        with open(path, "rb") as handle:
            image = handle.read(6) == b"SIMPLE" or path.suffix == ".fz"
        name = _bare(path)
        if not image:
            if text:
                return path.name
            advice.fail(f"{given} is not a frame", "give a FITS image")
        if self.frames.setdefault(name, path).resolve() != path.resolve():
            advice.fail(f"Two frames are called {name}: {self.frames[name]} and {path}",
                        "rename one: the spectra are named after them")
        return name

    def several(self, given: str) -> list[str]:
        from ..core import images

        return [self.frame(str(spec.path)) for spec in images.expand(given)] \
            if given.strip() else []

    # -- the steps
    def extraction(self) -> dict:
        p = self.p
        return dict(
            line=p.line, nsum=p.nsum, lower=p.lower, upper=p.upper, b_function=p.b_function,
            b_order=p.b_order, b_sample=p.b_sample, b_naverage=p.b_naverage,
            b_niterate=p.b_niterate, b_low_reject=p.b_low, b_high_reject=p.b_high,
            width=p.width, radius=p.width, threshold=10.0, nfind=1, minsep=1.0,
            ylevel=p.ylevel, peak=True, bkg=True, t_nsum=p.nsum, t_step=p.t_step, t_nlost=3,
            t_function=p.t_function, t_order=p.t_order, t_niterate=p.t_niterate,
            t_low_reject=p.t_low, t_high_reject=p.t_high, background=p.background,
            weights=p.weights, pfit=p.pfit, readnoise=p.readnoise, gain=p.gain,
            lsigma=p.lsigma, usigma=p.usigma, clean=p.clean, recenter=False, resize=False,
            edit=False, trace=False, fittrace=False, database=self.home)

    def apertures(self, name: str) -> None:
        """sproc's first step: a frame without apertures gets them."""
        if self.record("ap", name).exists() and not self.p.redo:
            return
        self.record("ap", name).unlink(missing_ok=True)
        self.say(f"Define apertures for {name}")
        self.task("apall", **self.extraction() | dict(
            input=str(self.copy(self.frames[name])), output=str(self.folder / "none.fits"),
            find=True, trace=True, extract=False, resize=self.p.resize,
            edit=self.p.interactive, fittrace=self.p.interactive))

    def extract(self, name: str, output: Path, reference: str = "", keep: bool = False,
                **changes) -> None:
        # apall writes the apertures it used, rounded; those in database/ stay as they were,
        # unless they were edited (keep).
        record = self.record("ap", name)
        before = record.read_bytes() if record.exists() else None
        self.task("apall", **self.extraction() | dict(
            input=str(self.copy(self.frames[name])), output=str(output), find=False,
            references=reference, extract=True) | changes)
        if keep:
            return
        if before is None:
            record.unlink(missing_ok=True)
        else:
            record.write_bytes(before)

    def settings(self, without=OUTSIDE) -> dict:
        return {k: v for k, v in self.p.model_dump().items() if k not in without}

    def reference(self, arc: str, spectrum: str) -> None:
        """sarcrefs: the first arc, in the first object's aperture, and its solution."""
        output, name = self.output(arc), f"{arc}.ms"
        made = _digest(self.frames[arc], self.content("ap", spectrum),
                       self.settings(OUTSIDE | FLUX))
        before = self.card(output, "HRWDKEY")
        known = self.record("id", name).exists()
        if before == made and known and not self.p.redo and \
                self.card(output, "HRWDSOL") == _digest(self.content("id", name)):
            self.kept.append(arc)
            return
        self.say(f"Extract arc reference image {arc}")
        work = self.folder / f"{name}.fits"
        work.unlink(missing_ok=True)
        self.extract(arc, work, spectrum, background="none", clean=False, weights="none")
        # A solution of yours, or one you changed since, is used; one made here for other
        # frames or parameters is not.
        if not known or self.p.redo or before not in (None, made):
            self.say(f"Determine dispersion solution for {arc}")
            self.record("id", name).unlink(missing_ok=True)
            self.identify(work)
        else:
            self.say(f"Use the dispersion solution of database/id{name}")
        self.mark(work, REFSPEC1=name)
        self.say(self.task("dispcor", input=str(work), output=output, samedisp=True,
                           ignoreaps=True, linearize=self.p.linearize, log=self.p.log,
                           flux=self.p.flux, database=self.home,
                           check=False).data["text"][-1])
        self.history(arc, output)
        self.mark(output, DISPCOR=0, HRWDKEY=made,
                  HRWDSOL=_digest(self.content("id", name)))
        self.made.append(arc)
        self.written += [output, self.record("id", name)]

    def identify(self, work: Path) -> None:
        p = self.p
        common = dict(image=str(work), coordlist=p.coordlist, section="middle line", nsum=1,
                      match=p.match, fwidth=p.fwidth, cradius=p.cradius, minsep=2.0,
                      threshold=p.threshold, function=p.i_function, order=p.i_order,
                      niterate=p.i_niterate, low_reject=p.i_low, high_reject=p.i_high,
                      crval=p.crval, cdelt=p.cdelt, database=self.home)
        if p.interactive:
            self.task("identify", interactive=True, **common)
        elif p.crval is None or p.cdelt is None:
            advice.fail(f"{_bare(work)}: no approximate wavelength or dispersion to start "
                        "from", "give --crval, the wavelength at the middle, and --cdelt, the "
                        "step of a pixel; or mark the lines yourself with --interactive")
        else:
            self.task("autoidentify", cddir="unknown", crsearch=-0.5, **common)

    def assign(self, name: str, arcs: list[str]) -> list[tuple[str, float]]:
        """refspectra: the arcs of one spectrum, and what each weighs."""
        from astropy.io import fits

        from ..core import refspec

        p = self.p
        frame = self.copy(self.frames[name])
        for arc in arcs:
            self.mark(self.copy(self.frames[arc]), REFSPEC1=arc)
        self.say(f"Assign arc spectra for {name}")
        if p.arctable.strip():
            arcs = [arc for arc in arcs if arc in self.table(name)]
            if not arcs:
                self.warnings.append(advice.warn(f"{p.arctable} gives no arc for {name}",
                                                 "add a line for it: object arc1,arc2"))
                return []
        assigned = self.task(
            "refspectra", input=[str(frame)],
            references=[str(self.folder / f"{arc}.fits") for arc in arcs],
            ignoreaps=False, select=p.select, sort=p.sort, group=p.group, time=p.time,
            timewrap=p.timewrap, override=True, database=self.home)
        for line in assigned.data.get("text", []):
            self.say(line)
        names, weights = refspec.read_keywords(fits.getheader(frame))
        if not names:
            self.say(f"No arc reference assigned for {name}")
        return list(zip(map(_bare, names), weights, strict=False))

    def wavelengths(self, name: str, work: Path, arcs: list[str], first: str) -> bool:
        """sdoarcs and dispcor: the arcs of one spectrum, in its own aperture."""
        p = self.p
        weights = self.assign(name, arcs)
        if not weights:
            return False
        cards = {}
        for k, (arc, weight) in enumerate(weights, 1):
            own = f"{name}{arc}.ms"
            self.say(f"Extract and reidentify arc spectrum {arc}")
            target = self.folder / f"{own}.fits"
            target.unlink(missing_ok=True)
            self.record("id", own).unlink(missing_ok=True)
            self.extract(arc, target, name, background="none", clean=False, weights="none")
            result = self.task(
                "reidentify", reference=str(self.folder / f"{first}.ms.fits"),
                images=str(target), interactive="yes" if p.interactive else "no",
                section="middle line", shift="0.", step=1, nsum=1, cradius=p.cradius,
                threshold=p.threshold, nlost=100, refit=p.refit, trace=False, newaps=True,
                addfeatures=p.addfeatures, coordlist=p.coordlist, match=p.match,
                maxfeatures=50, minsep=2.0, database=self.home, logfiles="")
            self.text += [line for line in result.data["text"] if line.startswith(own)]
            cards[f"REFSPEC{k}"] = own if len(weights) == 1 else f"{own} {weight:.8g}"
        self.mark(work, **cards)
        self.say(f"Dispersion correct {name}")
        done = work.with_name(f"{name}.w.fits")
        result = self.task("dispcor", input=str(work), output=done,
                           table=str(self.output(first)), linearize=p.linearize, log=p.log,
                           flux=p.flux, ignoreaps=True, database=self.home, check=False)
        self.say(result.data["text"][-1])
        done.replace(work)
        self.mark(work, DISPCOR=0)
        return True

    def table(self, name: str) -> list[str]:
        """The arcs the table gives a spectrum; a line without any repeats the last ones."""
        from ..core import images

        last, found = "", []
        for words in map(str.split, Path(self.p.arctable).read_text(
                encoding="utf-8").splitlines()):
            if words and not words[0].startswith("#"):
                last = words[1] if len(words) > 1 else last
                if name in [_bare(spec.path) for spec in images.expand(words[0])]:
                    found = [_bare(spec.path) for spec in images.expand(last)] if last else []
        return found

    def spectrum(self, name: str, arcs: list[str], **changes) -> Path | None:
        """One spectrum, extracted and in wavelength, in the folder."""
        work = self.folder / f"{name}.{self.ext}.fits"
        work.unlink(missing_ok=True)
        self.say(f"Extract spectrum {name}")
        self.extract(name, work, **changes)
        if arcs and not self.wavelengths(name, work, arcs, arcs[0]):
            return None
        return work

    def key(self, name: str, arcs: list[str], *more) -> str:
        p = self.p
        return _digest(self.frames[name], [self.content("ap", name)], self.settings(),
                       [_digest(self.frames[a]) for a in arcs],
                       self.content("id", f"{arcs[0]}.ms") if arcs else "",
                       Path(p.arctable) if p.arctable.strip() else "", *more)

    def same(self, name: str, key: str) -> bool:
        if not self.p.redo and self.card(self.output(name), "HRWDKEY") == key:
            self.kept.append(name)
            return True
        return False

    def calibrate(self, name: str, work: Path) -> None:
        p = self.p
        if p.extcor:
            self.say(f"Extinction correct {name}")
        if p.fluxcal:
            self.say(f"Flux calibrate {name}")
        done = work.with_name(f"{name}.f.fits")
        self.task("calibrate", input=str(work), output=done, extinct=p.extcor, flux=p.fluxcal,
                  extinction=p.extinction, ignoreaps=self.together, database=self.home,
                  sensitivity=str(self.home / "sens"), fnu=p.fnu)
        done.replace(work)

    def finish(self, name: str, work: Path, key: str) -> None:
        self.history(name, work)
        self.mark(work, HRWDKEY=key)
        shutil.move(work, self.output(name))
        self.made.append(name)
        self.written.append(self.output(name))

    def curves(self) -> list[Path]:
        """The sensitivity functions there are."""
        return [p for p in [self.home / "sens.fits"] if p.exists()] if self.together \
            else sorted(self.home.glob("sens.[0-9][0-9][0-9][0-9].fits"))

    def bands(self) -> dict:
        """standard's own parameters, besides the star and the site."""
        return {"samestar": False}

    def ratio(self, path: Path, divisor: Path) -> None:
        """The spectra over others, in their place."""
        done = path.with_name("divided.fits")
        self.task("sarith", input1=str(path), op="/", input2=str(divisor), output=str(done),
                  clobber=True)
        done.replace(path)

    def sensitivity(self, standards: list[str], arcs: list[str]) -> None:
        """sfluxcal: every standard measured, and the sensitivity function."""
        p = self.p
        std = self.home / "std"
        keys = {name: self.key(name, arcs, standards) for name in standards}
        if self.curves() and std.exists() and all(self.same(n, k) for n, k in keys.items()):
            return
        self.kept = [n for n in self.kept if n not in standards]
        given = [n.strip() for n in p.star_name.split(",") if n.strip()]
        if given and len(given) not in (1, len(standards)):
            advice.fail(f"{len(standards)} standards and {len(given)} names",
                        "give --star-name one name for each standard")
        measured, ready = self.folder / "std", {}
        for k, name in enumerate(standards):
            work = self.spectrum(name, arcs)
            if work is None:
                continue
            self.say(f"Compile standard star fluxes for {name}")
            self.task("standard", input=str(work), output=measured, **self.bands(),
                      star_name=given[min(k, len(given) - 1)] if given else "",
                      caldir=p.caldir, extinction=p.extinction, observatory=p.observatory)
            ready[name] = work
        if not ready:
            advice.fail("No standard star data", "check the standards' arcs, or leave "
                                                 "--fluxcal out")
        self.say("Compute sensitivity function")
        made = self.folder / "sens"
        self.task("sensfunc", standards=measured, sensitivity=str(made),
                  ignoreaps=self.together,
                  extinction=p.extinction, newextinction="", function=p.s_function,
                  order=p.s_order, interactive=p.interactive, database=self.folder,
                  logfile="")
        shutil.move(measured, std)
        for old in self.curves():
            old.unlink()
        for path in self.folder.glob("sens.*fits"):
            shutil.move(path, self.home / path.name)
        self.written += [std, *self.curves()]
        for name, work in ready.items():
            self.calibrate(name, work)
            self.finish(name, work, keys[name])


@register
class Doslit(Task[DoslitParams]):
    """IRAF's doslit, from noao/imred/src/doslit. Checked against IRAF 2.18."""

    name = "doslit"
    package = "specred"
    description = "Extract and calibrate long-slit spectra, from the frames to flux."
    Params = DoslitParams

    def plan(self, params: DoslitParams) -> list[Step]:
        steps = [Step("apertures", f"{params.objects}, {params.width:g} pixels wide",
                      why=WHY["apertures"])]
        if params.dispcor:
            steps.append(Step("solution", params.arcs or "the arcs among the objects",
                              why=WHY["solution"]))
            if params.fluxcal:
                steps.append(Step("sensitivity", params.standards, why=WHY["sensitivity"]))
        steps.append(Step("extract", ("variance" if params.clean else params.weights)
                          + f" weights, sky {params.background}", why=WHY["extract"]))
        if params.dispcor:
            steps.append(Step("arcs", params.arctable or f"{params.select}, by {params.sort}",
                              why=WHY["arcs"]))
            what = [w for w, on in (("extinction", params.extcor), ("flux", params.fluxcal))
                    if on]
            if what:
                steps.append(Step("calibrate", " and ".join(what), why=WHY["calibrate"]))
        return [*steps, Step("write", "<name>.ms.fits, a file for each")]

    @staticmethod
    def _sorted(params, run: _Run) -> tuple[list[str], list[str], list[str]]:
        """sgetspec: the objects, arcs and standards, by name, each once."""
        from astropy.io import fits

        from ..core import images

        found: dict[str, list[str]] = {"objects": [], "arcs": [], "standards": []}
        tables = ""
        if params.arctable.strip():
            if not Path(params.arctable).is_file():
                advice.fail(f"{params.arctable} not found", "check the name",
                            FileNotFoundError)
            lines = Path(params.arctable).read_text(encoding="utf-8").splitlines()
            tables = ",".join(w[1] for w in map(str.split, lines)
                              if len(w) > 1 and not w[0].startswith("#"))
        left: dict = {}
        for kind, given in (("arcs", params.arcs), ("arcs", tables),
                            ("standards", getattr(params, "standards", "")),
                            ("objects", params.objects)):
            for spec in images.expand(given) if given.strip() else []:
                path = Path(spec.path)
                # std.fits first: std is also the file the standards' measures go to.
                full = Path(f"{path}.fits")
                path = full if full.exists() else path
                if not path.exists():
                    advice.fail(f"{path} not found", "check the name", FileNotFoundError)
                name = _bare(path)
                if run.frames.setdefault(name, path).resolve() != path.resolve():
                    advice.fail(f"Two frames are called {name}: {run.frames[name]} and {path}",
                                "rename one: the spectra are named after them")
                with fits.open(path, memmap=False) as hdul:
                    header = hdul[0].header
                    kindof = str(header.get("IMAGETYP", "")).strip().lower()
                    if any(h.header.get("EXTNAME") == "SPEC" for h in hdul):
                        continue                # already extracted
                target = kind
                if kindof in ("comp", "comparison"):
                    target = "arcs" if kind == "objects" else kind
                elif kindof and (kind == "arcs" or (kind == "objects" and kindof != "object")):
                    run.warnings.append(advice.warn(
                        f"{name} was left out: its IMAGETYP is {kindof}",
                        "correct it with hedit if it is wrong"))
                    left.setdefault(kind, []).append((spec.path, kindof))
                    continue
                if name not in found[target]:
                    found[target].append(name)
        for kind, what, right in (("objects", "No object spectra", "object"),
                                  ("arcs", "No reference arcs", "comp")):
            if left.get(kind) and not found[kind] and (kind == "objects" or params.dispcor):
                path, kindof = left[kind][0]
                advice.fail(f"{what}: {path} was left out, because its IMAGETYP is {kindof} "
                            f"and not {right}",
                            f"if the frame is one, harwood hedit {path} IMAGETYP --value "
                            f"{right}, and the same for the others")
        found["objects"] = [n for n in found["objects"] if n not in found["standards"]
                            or not (params.dispcor and getattr(params, "fluxcal", False))]
        return found["objects"], found["arcs"], found["standards"]

    def execute(self, params: DoslitParams) -> TaskResult:
        if not params.dispcor and (params.extcor or params.fluxcal):
            advice.fail("Extinction and flux need wavelengths", "leave --no-dispcor out")
        params.database.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as folder:
            run = _Run(params, Path(folder))
            objects, arcs, standards = self._sorted(params, run)
            if not objects and not (params.fluxcal and standards):
                advice.fail("No object spectra", "check the names, and their IMAGETYP")
            if params.dispcor and not arcs:
                advice.fail("No reference arcs",
                            "give --arcs, or --no-dispcor to only extract")
            if params.fluxcal and not standards:
                advice.fail("No standard stars", "give --standards, or leave --fluxcal out")
            if not params.fluxcal:
                standards = []
            if not params.dispcor:
                arcs = []
            for name in [*objects, *standards]:
                run.apertures(name)
            if arcs:
                run.reference(arcs[0], (objects or standards)[0])
                # What reidentify starts from: the arc in pixels, with its solution.
                work = run.folder / f"{arcs[0]}.ms.fits"
                if not work.exists():
                    run.extract(arcs[0], work, (objects or standards)[0], background="none",
                                clean=False, weights="none")
            if standards:
                run.sensitivity(standards, arcs)
            sens = run.home / "sens.fits" if standards else ""
            for name in objects:
                key = run.key(name, arcs, sens)
                if run.same(name, key):
                    continue
                work = run.spectrum(name, arcs, saturation=params.datamax)
                if work is None:
                    continue
                if params.extcor or params.fluxcal:
                    run.calibrate(name, work)
                run.finish(name, work, key)
            run.clear()
        steps = self.plan(params)
        steps[-1].measured = {"made": len(run.made), "up to date": len(run.kept)}
        if run.kept:
            run.say(f"Up to date: {', '.join(run.kept)}")
        return TaskResult(outputs=run.written, steps=steps, warnings=run.warnings,
                          data={"text": run.text},
                          history=[f"doslit: {', '.join(run.made) or 'nothing to do'}"])
