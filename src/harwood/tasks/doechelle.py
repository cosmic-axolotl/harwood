"""imred.echelle's doecslit and dofoe: an echelle night, from the frames to the spectra.

IRAF's scripts of noao/imred/src/doecslit and noao/imred/src/dofoe over harwood's own tasks,
on copies of the frames, as doslit does; see there for what is not IRAF's. An echelle's lines
are identified by ecidentify, by hand: there is no autoidentify for one. A night after the
first can start from an earlier solution instead (--solution)."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult
from .doslit import FLUX, OUTSIDE, SPLINES, Doslit, _digest, _Run

WHY = {
    "apertures": "Where each order falls on the detector, found on one bright frame. The "
                 "orders do not move apart from each other, so the other frames start from "
                 "them.",
    "scatter": "Between the orders there should be no light. What is there lies under them "
               "too, and is fitted and taken off the whole frame.",
    "response": "How each pixel along each order answers: the flat's spectra over their own "
                "smooth shape, brought to a mean of 1.",
    "solution": "The first arc gives the wavelength of each pixel, by one surface in pixel "
                "and order for all the orders. The other arcs start from its lines.",
    "sensitivity": "The counts of the standard stars against their known fluxes, for each "
                   "order by itself: the blaze makes each a curve of its own.",
    "extract": "The light across each order is summed at each wavelength.",
    "arcs": "The arcs before and after each exposure, with their lines found again, and the "
            "solution interpolated to its time.",
    "fibres": "The arc lamp shone through the second fibre during the exposure itself: how "
              "far its lines are from the arc's is how far the spectrograph had moved.",
    "calibrate": "The extinction at the airmass of each exposure, and the sensitivity of "
                 "each order.",
}
BACKGROUNDS = Literal["none", "scattered", "average", "median", "minimum", "fit"]


class EchelleNightParams(TaskParams):
    """What the two have in common: IRAF's sparams and params."""

    objects: str = Field(..., description="Frames of the objects, with the bias and the bad "
                                          "pixels done. Commas, globs and @lists expand; arcs "
                                          "among them (IMAGETYP comp) are taken as arcs.",
                         json_schema_extra={"positional": True})
    apref: str = Field("", description="The frame the orders are found on: bright in every "
                                       "one. Empty: the flat, or the first object.")
    arcs: str = Field("", description="Frames of the arcs. The first gives the solution the "
                                      "others start from.")
    arctable: str = Field("", description="A file that says which arcs go with which object, "
                                          "'object arc1,arc2' on each line. Empty: by time.")
    solution: str = Field("", description="An echelle arc identified before, in database/ "
                                          "(ec<name>): the first arc starts from it, and no "
                                          "line has to be marked.")
    readnoise: str = Field("0.", description="Read noise in electrons, or its keyword.")
    gain: str = Field("1.", description="Electrons per count, or its keyword.")
    datamax: float | None = Field(None, description="Counts above this are cosmic rays or "
                                                    "saturated, with --clean.")
    norders: int = Field(10, ge=1, description="Number of orders.")
    width: float = Field(5.0, gt=0, description="Width of an order's profile, in pixels.")
    background: BACKGROUNDS = Field("none", description="What to take off: the light "
                                                        "scattered between the orders, or a "
                                                        "sky from b_sample.")
    clean: bool = Field(False, description="Detect and replace cosmic rays and bad pixels?")
    dispcor: bool = Field(True, description="Put wavelengths on the spectra?")
    interactive: bool = Field(False, description="Look at every step: the apertures, their "
                                                 "traces, the scattered light and the arc's "
                                                 "lines, each in its window.")
    redo: bool = Field(False, description="Do everything again, apertures and lines too.")
    observatory: str = Field("", description="For the airmass. Empty: OBSERVAT, or the "
                                             "project's.")
    line: int | None = Field(None, description="Line the profile is taken at. Empty: the "
                                               "middle.")
    nsum: int = Field(10, description="Lines summed for it (negative: their median).")
    ylevel: float = Field(0.05, description="When resizing, the fraction of the peak the "
                                            "limits go down to.")
    t_step: int = Field(10, ge=1, description="Lines between traced points.")
    t_function: SPLINES = Field("spline3", description="The trace's function.")
    t_order: int = Field(2, ge=1, description="Its order.")
    t_niterate: int = Field(1, ge=0, description="Its rejection passes.")
    t_low: float = Field(3.0, ge=0, description="Rejected below, in sigmas.")
    t_high: float = Field(3.0, ge=0, description="Rejected above, in sigmas.")
    buffer: float = Field(1.0, ge=0, description="With --background scattered, pixels left "
                                                 "out beside each order.")
    s1_function: SPLINES = Field("spline3", description="The scattered light's function "
                                                        "across the orders.")
    s1_order: int = Field(1, ge=1, description="Its order.")
    s1_niterate: int = Field(5, ge=0, description="Its rejection passes.")
    s1_low: float = Field(5.0, ge=0, description="Rejected below, in sigmas.")
    s1_high: float = Field(2.0, ge=0, description="Rejected above, in sigmas.")
    s2_function: SPLINES = Field("spline3", description="Its function along them.")
    s2_order: int = Field(1, ge=1, description="Its order.")
    b_function: SPLINES = Field("legendre", description="The sky's function.")
    b_order: int = Field(1, ge=1, description="Its order.")
    b_sample: str = Field("", description="Where the sky is, from the centre.")
    b_naverage: int = Field(-100, description="Pixels averaged (negative: their median).")
    b_niterate: int = Field(0, ge=0, description="Its rejection passes.")
    b_low: float = Field(3.0, ge=0, description="Rejected below, in sigmas.")
    b_high: float = Field(3.0, ge=0, description="Rejected above, in sigmas.")
    weights: Literal["none", "variance"] = Field("none", description="Plain sum, or optimal "
                                                                     "extraction.")
    pfit: Literal["fit1d", "fit2d"] = Field("fit1d", description="How the profile is fitted "
                                                                 "for it.")
    lsigma: float = Field(3.0, ge=0, description="With --clean, rejected below, in sigmas.")
    usigma: float = Field(3.0, ge=0, description="With --clean, rejected above.")
    threshold: float = Field(10.0, ge=0, description="Least height of an arc line, in counts.")
    coordlist: str = Field("linelists$thar.dat", description="The arc's line list.")
    match: float = Field(1.0, gt=0, description="How near a line of the list has to be, in "
                                                "Angstroms.")
    fwidth: float = Field(4.0, gt=0, description="Width of the arc lines, in pixels.")
    cradius: float = Field(10.0, gt=0, description="How far a line is looked for, in pixels.")
    i_function: Literal["legendre", "chebyshev"] = Field(
        "legendre", description="The dispersion surface's function.")
    i_xorder: int = Field(3, ge=1, description="Its order along the dispersion.")
    i_yorder: int = Field(3, ge=1, description="Its order across the orders.")
    i_niterate: int = Field(3, ge=0, description="Its rejection passes.")
    i_low: float = Field(3.0, ge=0, description="Rejected below, in sigmas.")
    i_high: float = Field(3.0, ge=0, description="Rejected above, in sigmas.")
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
    database: Path = Field(Path("."), description="Reduction directory: the spectra go there, "
                                                  "beside database/.")


class DoecslitParams(EchelleNightParams):
    standards: str = Field("", description="Frames of the standard stars, for --fluxcal.")
    extcor: bool = Field(False, description="Correct the atmospheric extinction?")
    fluxcal: bool = Field(False, description="Calibrate in flux, with the standards?")
    resize: bool = Field(False, description="Fit the apertures' limits to each profile?")
    trace: bool = Field(True, description="Follow the orders on each frame? If not, they run "
                                          "as on the reference.")
    refit: bool = Field(True, description="Fit the surface again for each arc, and not only "
                                          "shift it?")
    b_sample: str = Field("", description="Where the sky is, from the centre. Empty: from one "
                                          "to two widths, at both sides.")
    star_name: str = Field("", description="The standards' names in the calibration "
                                           "directory, one for each. Empty: their OBJECT.")
    extinction: str = Field("onedstds$kpnoextinct.dat", description="The site's extinction "
                                                                    "curve.")
    caldir: str = Field("onedstds$spechayescal/", description="The standards' calibration "
                                                              "directory.")
    bandwidth: float = Field(10.0, gt=0, description="Width of the bands the standards are "
                                                     "measured in, in Angstroms.")
    bandsep: float = Field(10.0, gt=0, description="From one band to the next.")
    s_function: SPLINES = Field("spline3", description="The sensitivity's function.")
    s_order: int = Field(1, ge=1, description="Its order.")
    fnu: bool = Field(False, description="Flux per hertz, not per Angstrom?")


class DofoeParams(EchelleNightParams):
    flat: str = Field("", description="The flat, a lamp through the fibres.")
    norders: int = Field(12, ge=1, description="Number of orders.")
    width: float = Field(4.0, gt=0, description="Width of a fibre's profile, in pixels.")
    arcaps: str = Field("2x2", description="Apertures of the arc fibre: 2x2 is every second "
                                           "one from the second. Empty: there is none, and "
                                           "each order is one aperture.")
    fitflat: bool = Field(True, description="Take the lamp's own colours, and the blaze, out "
                                            "of the flat?")
    lower: float = Field(-3.0, description="An aperture's lower limit, from its centre.")
    upper: float = Field(3.0, description="Its upper limit.")
    b_order: int = Field(2, ge=1, description="Its order.")
    b_sample: str = Field("-10:-6,6:10", description="Where the sky is, from the centre.")
    b_naverage: int = Field(-3, description="Pixels averaged (negative: their median).")
    f_function: SPLINES = Field("spline3", description="The function of the flat's shape.")
    f_order: int = Field(20, ge=1, description="Its order.")
    cradius: float = Field(4.0, gt=0, description="How far a line is looked for, in pixels.")
    i_function: Literal["legendre", "chebyshev"] = Field(
        "chebyshev", description="The dispersion surface's function.")


#: What the arc's solution does not depend on.
LATER = FLUX | {"clean", "datamax", "lsigma", "usigma", "select", "sort", "group", "time",
                "timewrap", "arctable", "bandwidth", "bandsep", "solution"}


class _Orders(_Run):
    """One doecslit."""

    ext = "ec"
    together = False
    p: DoecslitParams

    def __init__(self, params, folder: Path) -> None:
        super().__init__(params, folder)
        self.apref = self.first = ""
        self.clear_of_light: set[str] = set()

    # -- extraction
    def limits(self) -> dict:
        p = self.p
        sky = p.b_sample or (f"{-2 * p.width:g}:{-p.width:g},{p.width:g}:{2 * p.width:g}")
        return dict(lower=-p.width / 2, upper=p.width / 2, minsep=max(1.0, p.width),
                    nfind=p.norders, b_sample=sky)

    def extraction(self) -> dict:
        p = self.p
        return dict(
            line=p.line, nsum=p.nsum, b_function=p.b_function, b_order=p.b_order,
            b_naverage=p.b_naverage, b_niterate=p.b_niterate, b_low_reject=p.b_low,
            b_high_reject=p.b_high, width=p.width, radius=p.width, threshold=10.0,
            ylevel=p.ylevel, peak=True, bkg=True, t_nsum=abs(p.nsum) or 1, t_step=p.t_step,
            t_nlost=3, t_function=p.t_function, t_order=p.t_order, t_niterate=p.t_niterate,
            t_low_reject=p.t_low, t_high_reject=p.t_high,
            background="none" if p.background == "scattered" else p.background,
            weights=p.weights, pfit=p.pfit, polysep=0.95, polyorder=10,
            readnoise=p.readnoise, gain=p.gain, lsigma=p.lsigma, usigma=p.usigma,
            clean=p.clean, recenter=False, resize=False, edit=False, trace=False,
            fittrace=False, database=self.home) | self.limits()

    def define(self, name: str, **changes) -> None:
        """The orders of the reference frame, or of another starting from them."""
        if self.record("ap", name).exists() and not self.p.redo:
            return
        self.record("ap", name).unlink(missing_ok=True)
        self.say(f"Set reference apertures for {name}" if name == self.apref
                 else f"Define apertures for {name}")
        result = self.task("apall", **self.extraction() | dict(
            input=str(self.copy(self.frames[name])), output=str(self.folder / "none.fits"),
            find=True, trace=True, extract=False, edit=self.p.interactive,
            fittrace=self.p.interactive) | changes)
        wanted, found = self.extraction()["nfind"], int(result.data["apertures"])
        if name == self.apref and found != wanted:
            self.warnings.append(advice.warn(
                f"{found} apertures were found on {name}, and {wanted} were asked for",
                "check them against the frame (apedit shows them), and --norders and "
                "--width" if not getattr(self.p, "arcaps", "").strip() else
                "each order counts twice, for the star's fibre and the arc's. If the "
                "instrument has one fibre, give --arcaps \"\"; if it has two, look at the "
                "frame with apedit, and check --norders and --width"))
        self.written.append(self.record("ap", name))

    def dark(self, name: str, reference: str = "", **changes) -> None:
        """apscatter: the frame's copy, without the light between the orders."""
        if self.p.background != "scattered" or name in self.clear_of_light:
            return
        p, copied = self.p, self.copy(self.frames[name])
        self.clear_of_light.add(name)
        if self.card(copied, "APSCATTE"):
            return
        self.say(f"Subtract scattered light in {name}")
        look = p.interactive and len(self.clear_of_light) == 1
        done = self.folder / "clear.fits"
        given = self.extraction()
        given.pop("background")
        record = self.record("ap", name)
        before = record.read_bytes() if record.exists() else None
        self.task("apscatter", **given | dict(
            input=str(copied), output=done, find=False, references=reference,
            buffer=p.buffer, function1=p.s1_function, order1=p.s1_order,
            niterate1=p.s1_niterate, low_reject1=p.s1_low, high_reject1=p.s1_high,
            function2=p.s2_function, order2=p.s2_order, fitscatter=look, fitsmooth=look)
            | changes)
        done.replace(copied)
        if before is None:
            record.unlink(missing_ok=True)
        elif not changes.get("recenter"):
            record.write_bytes(before)

    # -- wavelengths
    def identify(self, work: Path) -> None:
        p, name = self.p, work.name.removesuffix(".fits")
        if p.solution:
            solution = p.solution.removesuffix(".fits")
            if not self.record("ec", solution).exists():
                advice.fail(f"There is no database/ec{solution}",
                            "copy it there from the night it was made in, or leave "
                            "--solution out", FileNotFoundError)
            self.follow(solution, work, shift="INDEF", refit=True)
            return
        if not p.interactive:
            advice.fail(f"{name} has no dispersion solution yet, and an echelle's lines are "
                        "marked by hand",
                        f"run it once with --interactive, or with --solution and an arc of "
                        f"another night; the solution stays in database/ec{name}")
        self.task("ecidentify", **self.marking(work))

    def marking(self, work: Path) -> dict:
        p = self.p
        return dict(images=str(work), coordlist=p.coordlist, match=p.match, maxfeatures=100,
                    zwidth=10.0, fwidth=p.fwidth, cradius=p.cradius, threshold=p.threshold,
                    minsep=2.0, function=p.i_function, xorder=p.i_xorder, yorder=p.i_yorder,
                    niterate=p.i_niterate, low_reject=p.i_low, high_reject=p.i_high,
                    autowrite=True, database=self.home)

    def follow(self, reference: str, work: Path, **changes) -> None:
        """ecreidentify, with the line it says."""
        p, name = self.p, work.name.removesuffix(".fits")
        self.record("ec", name).unlink(missing_ok=True)
        result = self.task("ecreidentify", **dict(
            images=str(work), reference=reference, shift="0", cradius=p.cradius,
            threshold=p.threshold, refit=getattr(p, "refit", True), logfiles="",
            database=self.home) | changes)
        self.text += [line for line in result.data["text"] if line.split()[0] == name]
        if not self.record("ec", name).exists():
            advice.fail(f"None of the lines of {reference} was found in {name}",
                        "check that it is an arc of the same lamp and the same setup, and "
                        "--threshold")

    def arc(self, arc: str, target: Path, reference: str) -> None:
        """An arc's spectra, in the apertures of `reference`."""
        target.unlink(missing_ok=True)
        self.extract(arc, target, reference, background="none", clean=False, weights="none")

    def solve(self, *depends) -> None:
        """sarcrefs: the first arc and its solution, and the wavelengths all go to."""
        arc, name = self.first, f"{self.first}.ec"
        output = self.output(arc)
        made = _digest(self.frames[arc], self.content("ap", self.apref),
                       self.settings(OUTSIDE | LATER), *depends)
        before = self.card(output, "HRWDKEY")
        known = self.record("ec", name).exists()
        if before == made and known and not self.p.redo and \
                self.card(output, "HRWDSOL") == _digest(self.content("ec", name)):
            self.kept.append(arc)
            return
        self.say(f"Extract arc reference image {arc}")
        work = self.folder / f"{name}.fits"
        self.arc(arc, work, self.apref)
        if not known or self.p.redo or before not in (None, made):
            self.say(f"Determine dispersion solution for {arc}")
            self.record("ec", name).unlink(missing_ok=True)
            self.identify(work)
            if not self.record("ec", name).exists():
                advice.fail(f"{arc} was left without a dispersion solution",
                            "mark at least two lines in each of three orders, f to fit them, "
                            "q to leave the fit and q to leave")
        else:
            self.say(f"Use the dispersion solution of database/ec{name}")
        self.solved()
        self.mark(work, REFSPEC1=name)
        self.correct(work, output, table="")
        self.history(arc, output)
        self.mark(output, DISPCOR=0, HRWDKEY=made, HRWDSOL=_digest(self.content("ec", name)))
        self.made.append(arc)
        self.written += [output, self.record("ec", name)]

    def solved(self) -> None:
        """What follows the first arc's solution."""

    def correct(self, work: Path, output: Path, table: str) -> None:
        p = self.p
        done = work.with_name(work.name.replace(".ec.fits", ".w.fits"))
        result = self.task("dispcor", input=str(work), output=done, table=table,
                           linearize=p.linearize, log=p.log, flux=p.flux, ignoreaps=False,
                           database=self.home, check=False)
        for line in result.data["text"]:
            self.say(line)
        shutil.move(done, output)

    def wavelengths(self, name: str, work: Path, arcs: list[str], first: str) -> bool:
        """sdoarcs and dispcor: the arcs of one spectrum, in its own apertures."""
        weights = self.assign(name, arcs)
        if not weights:
            return False
        cards = {}
        for k, (arc, weight) in enumerate(weights, 1):
            self.one_arc(name, work, arc, k, cards)
            if len(weights) > 1:
                cards[f"REFSPEC{k}"] += f" {weight:.8g}"
        self.mark(work, **cards)
        self.say(f"Dispersion correct {name}")
        self.correct(work, work, str(self.output(first)))
        self.mark(work, DISPCOR=0)
        return True

    def one_arc(self, name: str, work: Path, arc: str, k: int, cards: dict) -> None:
        own = f"{name}{arc}.ec"
        self.say(f"Extract and reidentify arc spectrum {arc}")
        target = self.folder / f"{own}.fits"
        self.arc(arc, target, name)
        self.follow(f"{self.first}.ec", target)
        cards[f"REFSPEC{k}"] = own

    # -- the rest of doslit's steps, for orders
    def spectrum(self, name: str, arcs: list[str], **changes) -> Path | None:
        self.dark(name)
        return super().spectrum(name, arcs, **changes)

    def bands(self) -> dict:
        return dict(samestar=True, bandwidth=self.p.bandwidth, bandsep=self.p.bandsep)

    def key(self, name: str, arcs: list[str], *more) -> str:
        return _digest(super().key(name, arcs),
                       self.content("ec", f"{arcs[0]}.ec") if arcs else "", *more)


class _Foe(_Orders):
    """One dofoe."""

    p: DofoeParams

    def __init__(self, params, folder: Path) -> None:
        super().__init__(params, folder)
        self.response: Path | None = None
        self.ready: set[str] = set()

    def limits(self) -> dict:
        p = self.p
        return dict(lower=p.lower, upper=p.upper, minsep=1.0, b_sample=p.b_sample,
                    nfind=p.norders * (2 if p.arcaps.strip() else 1))

    #: aprecenter for a frame that starts from the reference's apertures
    moved = dict(recenter=True, npeaks=0.5)

    def respond(self, flat: str) -> str:
        """response: the flat's spectra over their shape; its key."""
        import numpy as np
        from astropy.io import fits

        from ..core import icfit, spectrum

        p = self.p
        if not flat:
            return ""
        name = f"{flat}norm"
        output = self.output(name)

        def fingerprint() -> str:
            return _digest(self.frames[flat], self.content("ap", self.apref),
                           self.settings(OUTSIDE | LATER - {"clean", "lsigma", "usigma"}))

        key = fingerprint()
        self.response = self.folder / output.name
        if not p.redo and self.card(output, "HRWDKEY") == key:
            shutil.copyfile(output, self.response)
            self.kept.append(name)
            return key
        self.say(f"Create response function {name}.ec")
        self.dark(flat, self.apref, **self.moved)
        key = fingerprint()     # apscatter centres the reference's apertures again, and keeps
        self.say(f"Extract flat field {flat}")
        self.extract(flat, self.response, self.apref,
                     **(dict(background="none") if flat == self.apref else self.moved))
        orders = spectrum.read(self.response)
        if p.fitflat:
            self.say(f"Fit and ratio flat field {flat}")
            spec = icfit.FitSpec(function=p.f_function, order=p.f_order, niterate=1,
                                 low_reject=0.0, high_reject=0.0)
            x = np.arange(1.0, len(orders[0].flux) + 1)
            if p.interactive:
                from ..viewer.icfit_panel import run as run_icfit

                middle = orders[len(orders) // 2]
                spec = run_icfit(x, middle.flux, spec, ylabel="counts", xlabel="pixel",
                                 title=f"dofoe · {flat}, aperture {middle.number}").spec
            for order in orders:
                shape = np.asarray(icfit.fit(x, order.flux, spec)(x), dtype=np.float32)
                order.flux = np.divide(order.flux, shape, out=np.zeros(len(x)),
                                       where=shape != 0)
                order.error = order.raw = order.sky = None
        self.say(f"Create the normalized response {name}.ec")
        mean = float(np.mean([order.flux for order in orders]))
        if not mean > 0:
            advice.fail(f"The flat {flat} has no light in its orders", "check the frame")
        for order in orders:
            order.flux = order.flux / mean
            order.error = order.raw = order.sky = None
        spectrum.write(self.response, orders, header=fits.getheader(self.response),
                       source=self.response.name)
        self.history(flat, self.response)
        self.mark(self.response, HRWDKEY=key)
        shutil.copyfile(self.response, output)
        self.made.append(name)
        self.written.append(output)
        return key

    def split(self, work: Path, arcfibre: Path) -> None:
        """scopy: the arc fibre's orders into a file of their own, both numbered from 1."""
        both = work.with_name("both.fits")
        work.replace(both)
        for target, apertures in ((arcfibre, self.p.arcaps), (work, f"!{self.p.arcaps}")):
            target.unlink(missing_ok=True)
            self.task("scopy", input=str(both), output=str(target), apertures=apertures,
                      renumber=True, clobber=True)
            if not target.exists():
                advice.fail(f"--arcaps {self.p.arcaps} leaves no aperture for the arc's "
                            "fibre" if target == arcfibre else
                            f"--arcaps {self.p.arcaps} leaves no aperture for the object's "
                            "fibre", "check it against the apertures: apedit shows them")

    def arc(self, arc: str, target: Path, reference: str) -> None:
        super().arc(arc, target, self.apref)
        if self.response is not None:
            self.ratio(target, self.response)
        if self.p.arcaps.strip():
            self.split(target, self.folder / f"{arc}arc.ec.fits")

    def solved(self) -> None:
        if self.p.arcaps.strip():
            self.follow(f"{self.first}.ec", self.folder / f"{self.first}arc.ec.fits",
                        refit=True)
        self.ready.add(self.first)

    def one_arc(self, name: str, work: Path, arc: str, k: int, cards: dict) -> None:
        p = self.p
        both = bool(p.arcaps.strip())
        if arc not in self.ready:
            if arc != self.first:
                self.say(f"Extract and reidentify arc spectrum {arc}")
                target = self.folder / f"{arc}.ec.fits"
                self.arc(arc, target, self.apref)
                if both:
                    self.follow(f"{self.first}arc.ec", self.folder / f"{arc}arc.ec.fits")
                self.follow(f"{self.first}.ec", target)
            self.ready.add(arc)
        cards[f"REFSPEC{k}"] = f"{arc}.ec"
        if both:
            own = self.folder / f"{name}arc{k}.ec.fits"
            shutil.copyfile(self.folder / f"{name}arc.ec.fits", own)
            self.say(f"Reidentify arc fibers in {name} with respect to {arc}")
            self.follow(f"{arc}arc.ec", own, refit=False)
            cards[f"REFSHFT{k}"] = own.name.removesuffix(".fits")

    def spectrum(self, name: str, arcs: list[str], **changes) -> Path | None:
        work = self.folder / f"{name}.ec.fits"
        work.unlink(missing_ok=True)
        self.dark(name, self.apref, **self.moved)
        self.say(f"Extract object spectrum {name}")
        self.extract(name, work, self.apref, **self.moved | changes)
        if self.response is not None:
            self.ratio(work, self.response)
        if arcs:
            if self.p.arcaps.strip():
                self.split(work, self.folder / f"{name}arc.ec.fits")
            if not self.wavelengths(name, work, arcs, arcs[0]):
                return None
        return work


class _Night(Task):
    """What the two tasks' execute has in common."""

    def _done(self, params, run: _Run) -> TaskResult:
        run.clear()
        steps = self.plan(params)
        steps[-1].measured = {"made": len(run.made), "up to date": len(run.kept)}
        if run.kept:
            run.say(f"Up to date: {', '.join(run.kept)}")
        return TaskResult(outputs=run.written, steps=steps, warnings=run.warnings,
                          data={"text": run.text},
                          history=[f"{self.name}: {', '.join(run.made) or 'nothing to do'}"])

    @staticmethod
    def _check(params, objects, arcs) -> None:
        if not objects:
            advice.fail("No object spectra", "check the names, and their IMAGETYP")
        if params.dispcor and not arcs:
            advice.fail("No reference arcs", "give --arcs, or --no-dispcor to only extract")

    @staticmethod
    def _extract_step(params) -> Step:
        way = params.background
        sky = "" if way in ("none", "scattered") else f", sky {way}"
        return Step("extract", ("variance" if params.clean else params.weights)
                    + f" weights{sky}", why=WHY["extract"])


@register
class Doecslit(_Night):
    """IRAF's doecslit, from noao/imred/src/doecslit. Checked against IRAF 2.18."""

    name = "doecslit"
    package = "echelle"
    description = "Extract and calibrate slit echelle spectra, from the frames to flux."
    Params = DoecslitParams

    def plan(self, params: DoecslitParams) -> list[Step]:
        p = params
        steps = [Step("apertures", f"{p.norders} orders on {p.apref or 'the first object'}",
                      why=WHY["apertures"])]
        if p.background == "scattered":
            steps.append(Step("scatter", f"{p.s1_function} order {p.s1_order} across, "
                                         f"{p.s2_function} order {p.s2_order} along",
                              why=WHY["scatter"]))
        if p.dispcor:
            steps.append(Step("solution", p.arcs or "the arcs among the objects",
                              why=WHY["solution"]))
            if p.fluxcal:
                steps.append(Step("sensitivity", p.standards, why=WHY["sensitivity"]))
        steps.append(self._extract_step(p))
        if p.dispcor:
            steps.append(Step("arcs", p.arctable or f"{p.select}, by {p.sort}",
                              why=WHY["arcs"]))
            what = [w for w, on in (("extinction", p.extcor), ("flux", p.fluxcal)) if on]
            if what:
                steps.append(Step("calibrate", " and ".join(what), why=WHY["calibrate"]))
        return [*steps, Step("write", "<name>.ec.fits, a file for each")]

    def execute(self, params: DoecslitParams) -> TaskResult:
        p = params
        if not p.dispcor and (p.extcor or p.fluxcal):
            advice.fail("Extinction and flux need wavelengths", "leave --no-dispcor out")
        p.database.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as folder:
            run = _Orders(p, Path(folder))
            objects, arcs, standards = Doslit._sorted(p, run)
            self._check(p, objects or standards, arcs)
            if p.fluxcal and not standards:
                advice.fail("No standard stars", "give --standards, or leave --fluxcal out")
            standards = standards if p.fluxcal else []
            arcs = arcs if p.dispcor else []
            run.apref = run.frame(p.apref) or (objects or standards)[0]
            run.define(run.apref, resize=p.resize)
            for name in [*objects, *standards]:
                if name != run.apref:
                    run.define(name, references=run.apref, recenter=True, resize=p.resize,
                               trace=p.trace)
            if arcs:
                run.first = arcs[0]
                run.solve()
            if standards:
                run.sensitivity(standards, arcs)
            for name in objects:
                key = run.key(name, arcs, *(run.curves() if standards else []))
                if run.same(name, key):
                    continue
                work = run.spectrum(name, arcs, saturation=p.datamax)
                if work is None:
                    continue
                if p.extcor or p.fluxcal:
                    run.calibrate(name, work)
                run.finish(name, work, key)
            return self._done(p, run)


@register
class Dofoe(_Night):
    """IRAF's dofoe, from noao/imred/src/dofoe. Checked against IRAF 2.18."""

    name = "dofoe"
    package = "echelle"
    description = "Extract and calibrate fibre echelle spectra, with an arc fibre or not."
    Params = DofoeParams

    def plan(self, params: DofoeParams) -> list[Step]:
        p = params
        steps = [Step("apertures", f"{p.norders} orders"
                      + (", two fibres in each," if p.arcaps.strip() else "")
                      + f" on {p.apref or p.flat or 'the first object'}",
                      why=WHY["apertures"])]
        if p.background == "scattered":
            steps.append(Step("scatter", f"{p.s1_function} order {p.s1_order} across, "
                                         f"{p.s2_function} order {p.s2_order} along",
                              why=WHY["scatter"]))
        if p.flat:
            steps.append(Step("response", p.flat, why=WHY["response"]))
        if p.dispcor:
            steps.append(Step("solution", p.arcs or "the arcs among the objects",
                              why=WHY["solution"]))
        steps.append(self._extract_step(p))
        if p.dispcor:
            steps.append(Step("arcs", p.arctable or f"{p.select}, by {p.sort}",
                              why=WHY["arcs"]))
            if p.arcaps.strip():
                steps.append(Step("fibres", f"apertures {p.arcaps}", why=WHY["fibres"]))
        return [*steps, Step("write", "<name>.ec.fits, a file for each")]

    def execute(self, params: DofoeParams) -> TaskResult:
        p = params
        p.database.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as folder:
            run = _Foe(p, Path(folder))
            objects, arcs, _ = Doslit._sorted(p, run)
            self._check(p, objects, arcs)
            arcs = arcs if p.dispcor else []
            flat = run.frame(p.flat)
            run.apref = run.frame(p.apref) or flat or objects[0]
            run.define(run.apref, resize=True)
            response = run.respond(flat)
            if arcs:
                run.first = arcs[0]
                run.solve(response)
            for name in objects:
                key = run.key(name, arcs, run.content("ap", run.apref), response)
                if run.same(name, key):
                    continue
                if arcs and run.first not in run.ready:     # up to date, but needed here
                    run.arc(run.first, run.folder / f"{run.first}.ec.fits", run.apref)
                    run.solved()
                work = run.spectrum(name, arcs, saturation=p.datamax)
                if work is not None:
                    run.finish(name, work, key)
            return self._done(p, run)
