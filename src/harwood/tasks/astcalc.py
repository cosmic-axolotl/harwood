"""astutil's calculators: expressions of the sky, headers edited with them, and the
exposure times, gratings and galactic coordinates worked out before a night.

astcalc, asthedit and astradius are one engine (core/astfunc.py); gratings shares
mkechelle's arithmetic, and ccdtime reads IRAF's tables of telescopes and detectors.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Literal

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult

WHY = {
    "commands": "A statement a line: `name = expression`, an expression alone for what it "
                "does (print, imput), and if, else, endif. The same statements run for "
                "each image and for each line of the table.",
    "header": "In asthedit a name is a keyword of the image: naming it in an expression "
              "reads it, giving it a value writes it, and alone on a line it is deleted. "
              "Names with $ are variables, which no header keeps.",
    "write": "The header is written once, after the last statement: an image whose "
             "statements stop halfway stays as it was. What each keyword said before goes "
             "to HISTORY.",
    "radius": "The image's coordinates are precessed to the centre's epoch, and the angle "
              "between the two is the test. The statements are IRAF's own, astradius.dat, "
              "and --commands takes others.",
}


def _live(params) -> bool:
    """Commands typed at a prompt, answered as they come."""
    return not params.commands and not params.do


def _lines(params) -> Iterable[str]:
    """The commands' lines: --do's, a file's, the standard input's, or typed."""
    from ..core import astfunc

    if params.do:
        return astfunc.divided(params.do)
    if params.commands in ("", "STDIN"):
        return _typed(params.prompt if not params.commands else "")
    path = Path(params.commands)
    if not path.is_file():
        advice.fail(f"Cannot open file ({params.commands})",
                    "commands is a file with a statement a line; --do takes one here",
                    FileNotFoundError)
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def _typed(prompt: str) -> Iterator[str]:
    while True:
        if prompt:
            sys.stdout.write(prompt)
            sys.stdout.flush()
        line = sys.stdin.readline()
        if not line:
            return
        yield line


def parameter(name: str):
    """clget's: a parameter of a harwood task, task.name, as `harwood lpar` has it."""
    from ..core import params as store
    from ..core.registry import exists, get_class

    task, dot, field = name.rpartition(".")
    if not dot or not exists(task):
        return None
    model = get_class(task).Params
    if field not in model.model_fields:
        return None
    found = store.resolve(task, model).get(field)
    return None if found is None else "INDEF" if found.value is None else found.value


def _defined(given: list[str]) -> dict[str, str]:
    out = {}
    for item in given:
        name, equals, value = item.partition("=")
        if not equals or not name.strip():
            advice.fail(f"--define {item} says no value",
                        "write it as name=value, as in --define tel.scale=12.5")
        out[name.strip()] = value.strip()
    return out


class Run:
    """The loop astcalc and asthedit share: the statements once for each image and line
    of the table, the first time as they are read."""

    def __init__(self, params, task: str, lines, given: dict, verbose: bool, update: bool,
                 oldstyle: bool = False, columns: str = ""):
        from ..core import astfunc, images

        self.astfunc, self.images = astfunc, images
        self.live = _live(params)
        self.said: list[str] = []
        self.calc = astfunc.Calculator(task, self._say, parameter)
        self.calc.given.update(given)
        self.lines, self.verbose, self.update = lines, verbose, update
        self.oldstyle, self.columns = oldstyle, columns.replace(",", " ").split()
        self.task = task
        self.saved: list[Path] = []
        self.opened = 0
        self.at = ""
        self.commands: list[tuple[str, str]] = []
        names = [p for p in params.images if p] if isinstance(params.images, list) else [
            params.images] if params.images else []
        self.specs = list(self._named(names))
        if names and not self.specs:
            advice.fail(f"nothing matched {', '.join(names)}", "check the names of the images",
                        FileNotFoundError)
        if params.table:
            table = Path(params.table)
            if not table.is_file():
                advice.fail(f"Cannot open file ({params.table})",
                            "table is a file with columns of values, a line for each image",
                            FileNotFoundError)
            self.calc.table = table.read_text(encoding="utf-8",
                                              errors="replace").splitlines()

    def _say(self, text: str) -> None:
        if self.live:
            sys.stdout.write(text)
            sys.stdout.flush()
        else:
            self.said.append(text)

    # ----------------------------------------------------------------- images

    def _named(self, names: list[str]):
        """Each image and what $I calls it: as it was given, or a list's own name."""
        for item in names:
            for piece in self.images.split_list(item):
                found = self.images.expand([piece])
                alone = len(found) == 1 and not any(ch in piece for ch in "*?@")
                for spec in found:
                    yield spec, piece if alone else str(spec)

    def _open(self, spec, label: str) -> bool:
        """The header of an image; one that cannot be read is said, and left."""
        try:
            hdul, hdu = self.images.open_hdu(spec)
        except (OSError, KeyError, ValueError, IndexError) as error:
            if self.task == "astcalc":
                advice.fail(f"Cannot open image ({label}): {error}",
                            "check the name, or run `harwood sections` on the template",
                            FileNotFoundError)
            self.calc.warnings.append(advice.warn(
                f"Cannot open image ({label})", "check the name; the others were done"))
            return False
        with hdul:
            header = hdu.header.copy()
        self.calc.image = self.astfunc.Header(header, label)
        self.opened += 1
        return True

    def _close(self, spec) -> None:
        im, self.calc.image = self.calc.image, None
        if im is None or not im.changes or not self.update:
            return
        for line in im.changes:
            im.header.add_history(line)
        try:
            hdul, hdu = self.images.open_hdu(spec, "update")
        except OSError as error:
            advice.fail(f"cannot write the header of {spec}: {error}",
                        "the file may be read only: work on a copy, or give --no-update")
        with hdul:
            hdu.header = im.header
        self.saved.append(spec.path)

    # ------------------------------------------------------------------- loop

    def _do(self, name: str, text: str) -> None:
        self.astfunc.evaluate(self.calc, name, text, self.verbose)

    def _start(self, name: str) -> None:
        self.calc.eval = True
        if self.task == "asthedit" and self.verbose:
            self._say(f"{name}:\n")
        if name or self.task == "asthedit":
            if self.verbose:
                self._say(f"  $I = {name}\n")
            self.calc.store("$I", self.astfunc.Op(self.astfunc.CHAR, name))

    def _first(self) -> None:
        """The statements as they are read; typed, one that fails is said and the next
        waited for."""
        if self.columns and self.calc.table is not None:
            fscan = 'fscan ("$' + '", "$'.join(self.columns) + '")'
            self.commands.append(("", fscan))
            self._do("", fscan)
        for line in self.astfunc.statements(self.lines):
            try:
                name, text = self.astfunc.split(line, self.task, self.oldstyle)
                if (name if self.task == "asthedit" else text) == "quit":
                    return
                self._do(name, text)
            except (ValueError, self.astfunc.TaskError) as error:
                if not self.live:
                    raise
                sys.stdout.write(f"{error}\n")
                continue
            self.commands.append((name, text))

    def go(self) -> None:
        calc, waiting = self.calc, list(self.specs)
        spec, label = None, ""
        try:
            if waiting:
                while waiting:
                    spec, label = waiting.pop(0)
                    if self._open(spec, label):
                        break
                    spec = None
                if spec is None:
                    return
            elif self.task == "asthedit":
                from astropy.io import fits

                calc.image = self.astfunc.Header(fits.Header(), "")
            self._start(label)
            self.astfunc.clock(calc, self.verbose)
            self._first()
            if spec is not None:
                self._close(spec)
            self._others(waiting)
        except (ValueError, self.astfunc.TaskError) as error:
            sys.stdout.write("".join(self.said))
            where = f" at {self.at or label}" if len(self.specs) > 1 else ""
            done = f"; {len(self.saved)} written before it" if self.saved else ""
            advice.fail(f"{error}{where}{done}",
                        "the statement that says it is the first that cannot be worked out; "
                        "strings go between quotes, and --verbose shows each value")

    def _others(self, waiting: list) -> None:
        calc = self.calc
        if not self.commands or not (waiting or (calc.table is not None and not self.specs)):
            return
        while waiting or not self.specs:
            if calc.table is not None and calc.row:
                if calc.row >= len(calc.table):
                    if self.task == "asthedit":
                        raise self.astfunc.TaskError("Premature end-of-file in table")
                    return
            elif not self.specs:
                return
            before, spec, label = calc.row, None, ""
            if self.specs:
                spec, label = waiting.pop(0)
                self.at = label
                if not self._open(spec, label):
                    continue
            self._start(label)
            for name, text in self.commands:
                self._do(name, text)
            if spec is not None:
                self._close(spec)
            elif calc.row == before:
                return

    def result(self, steps: list[Step]) -> TaskResult:
        by = {step.action: step for step in steps}
        by["evaluate"].measured = {"statements": len(self.commands), "images": self.opened,
                                   "table lines": self.calc.row}
        if "write" in by:
            by["write"].measured = {"images": len(self.saved)}
        text = "".join(self.said)
        return TaskResult(outputs=self.saved, steps=steps, stdout=text.splitlines(),
                          warnings=self.calc.warnings,
                          data={"images": self.opened, "written": len(self.saved),
                                "variables": {k: v.value if v.type == "c" else v.value.item()
                                              for k, v in self.calc.symbols.items()}})


_DO = Field("", description="Statements given here instead of in a file, separated by ;")
_DEFINE = Field([], description="Values for clget, name=value; a harwood task's parameter, "
                                "task.name, is found without it.")
_TABLE = ("A text file of columns, a line for each image: words, or strings between quotes, "
          "separated by blanks.")


class AstcalcParams(TaskParams):
    commands: str = Field(
        "", description="File of statements, one a line. Empty, they are typed at a prompt; "
                        "STDIN reads them with none.",
        json_schema_extra={"positional": True})
    images: list[str] = Field([], description="Images whose headers imget, imput and imdel "
                                              "work on; the statements run once for each.")
    table: str = Field("", description=_TABLE + " fscan reads the next one.")
    do: str = _DO
    define: list[str] = _DEFINE
    prompt: str = Field("astcalc> ", description="The prompt, when statements are typed.")
    verbose: bool = Field(False, description="Print each variable as it is set.")


@register
class Astcalc(Task[AstcalcParams]):
    """IRAF's astcalc: a calculator with the functions of the sky (sexstr, epoch, julday,
    mst, precess, airmass, eairmass, obsdb, arcsep), of headers (imget, imput, imdel) and
    of text (print, printf, format, scan, fscan). What it prints and writes is IRAF's on 42
    files of statements."""

    name = "astcalc"
    package = "astutil"
    description = "Astronomical calculator: epochs, sidereal times, airmasses, headers."
    Params = AstcalcParams

    def plan(self, params: AstcalcParams) -> list[Step]:
        where = params.do or params.commands or "typed"
        return [Step("evaluate", where, why=WHY["commands"]),
                Step("write", "the headers imput and imdel change", why=WHY["write"],
                     skipped=not params.images, reason="no image")]

    def execute(self, params: AstcalcParams) -> TaskResult:
        run = Run(params, "astcalc", None, _defined(params.define), params.verbose, True)
        run.lines = _lines(params)
        run.go()
        return run.result(self.plan(params))


class AsthEditParams(TaskParams):
    images: list[str] = Field(..., description="Images to edit. Globs and @lists expand; "
                                               "\"\" for none, a calculator.",
                              json_schema_extra={"positional": True})
    commands: str = Field(
        "", description="File of statements, one a line: KEYWORD = expression, or KEYWORD "
                        "alone to delete it. Empty, they are typed at a prompt.")
    table: str = Field("", description=_TABLE)
    colnames: str = Field("", description="Names for the table's columns: with "
                                          "\"name ra\", $name and $ra are the image's.")
    do: str = _DO
    define: list[str] = _DEFINE
    prompt: str = Field("asthedit> ", description="The prompt, when statements are typed.")
    update: bool = Field(True, description="Write the headers. Off, with --verbose, it "
                                           "shows what would be.")
    verbose: bool = Field(False, description="Print each keyword's old and new value.")
    oldstyle: bool = Field(False, description="Read KEYWORD expression, without the =.")


@register
class AsthEdit(Task[AsthEditParams]):
    """IRAF's asthedit: header keywords set by expressions over the header, with
    astcalc's functions. The cards are IRAF's on 14 runs, and what each keyword said
    before is kept in HISTORY."""

    name = "asthedit"
    package = "astutil"
    description = "Edit headers by expressions with astronomical functions."
    Params = AsthEditParams

    def plan(self, params: AsthEditParams) -> list[Step]:
        where = params.do or params.commands or "typed"
        return [Step("evaluate", f"{where}, on {', '.join(params.images) or 'no image'}",
                     why=WHY["header"]),
                Step("write", "each header, in place", why=WHY["write"],
                     skipped=not params.update, reason="--no-update")]

    def execute(self, params: AsthEditParams) -> TaskResult:
        run = Run(params, "asthedit", None, _defined(params.define), params.verbose,
                  params.update, params.oldstyle, params.colnames)
        run.lines = _lines(params)
        run.go()
        if not params.update and run.opened:
            run.calc.warnings.append(advice.note(
                "--no-update was given, so no header was written",
                "run it again without it to write them"))
        return run.result(self.plan(params))


ASTRADIUS = Path(__file__).resolve().parent.parent / "data" / "iraf" / "astutil" / \
    "astradius.dat"


class AstradiusParams(TaskParams):
    images: list[str] = Field(..., description="Images to test. Globs and @lists expand.",
                              json_schema_extra={"positional": True})
    racenter: str = Field(..., description="Right ascension of the centre, hours: 12:30:05.",
                          json_schema_extra={"positional": True})
    deccenter: str = Field(..., description="Declination of the centre, degrees.",
                           json_schema_extra={"positional": True})
    epcenter: float = Field(2000.0, description="Epoch of the centre's coordinates.")
    radius: float = Field(60.0, gt=0, description="The radius, in arc seconds.")
    ra: str = Field("RA", description="Keyword holding the right ascension, hours.")
    dec: str = Field("DEC", description="Keyword holding the declination, degrees.")
    epoch: str = Field("EPOCH", description="Keyword holding the coordinates' epoch; "
                                            "without it, the date's.")
    date_obs: str = Field("DATE-OBS", description="Keyword holding the date.")
    ut: str = Field("UT", description="Keyword holding the UT.")
    commands: str = Field("", description="astcalc statements to run instead of IRAF's "
                                          "astradius.dat, for another test or listing.")


@register
class Astradius(Task[AstradiusParams]):
    """IRAF's astradius: the images whose coordinates, precessed to the centre's epoch,
    fall within a radius of it, with their titles."""

    name = "astradius"
    package = "astutil"
    description = "Find the images within a circle on the sky."
    Params = AstradiusParams

    def plan(self, params: AstradiusParams) -> list[Step]:
        return [Step("evaluate", f"{', '.join(params.images)} within {params.radius:g}\" of "
                                 f"{params.racenter} {params.deccenter} "
                                 f"({params.epcenter:g})", why=WHY["radius"])]

    def execute(self, params: AstradiusParams) -> TaskResult:
        from types import SimpleNamespace

        given = {f"astradius.{name}": str(getattr(params, name))
                 for name in ("racenter", "deccenter", "epcenter", "radius")}
        given.update({f"keywpars.{name}": getattr(params, name)
                      for name in ("ra", "dec", "epoch", "date_obs", "ut")})
        own = SimpleNamespace(images=params.images, table="", do="", prompt="",
                              commands=params.commands or str(ASTRADIUS))
        run = Run(own, "astcalc", None, given, False, bool(params.commands))
        run.lines = _lines(own)
        run.go()
        result = run.result(self.plan(params))
        result.data = {"images": run.opened, "found": len(result.stdout or [])}
        return result


# ----------------------------------------------------------------- galactic


class GalacticParams(TaskParams):
    input: list[str] = Field(
        ..., description="Files of coordinates: ra dec, hours and degrees, or longitude and "
                         "latitude, and the year if it is not 1950. STDIN reads them from "
                         "the terminal.", json_schema_extra={"positional": True})
    in_coords: Literal["equatorial", "galactic"] = Field(
        "equatorial", description="What the file has; the other is worked out.")
    print_coords: bool = Field(True, description="Print the coordinates read, too.")


@register
class Galactic(Task[GalacticParams]):
    """IRAF's galactic: equatorial coordinates to galactic ones and back, a list at a
    time, printed as it prints them."""

    name = "galactic"
    package = "astutil"
    description = "Convert between equatorial and galactic coordinates."
    Params = GalacticParams

    def plan(self, params: GalacticParams) -> list[Step]:
        to = "galactic" if params.in_coords == "equatorial" else "equatorial"
        return [Step("compute", f"{params.in_coords} to {to}, by way of B1950",
                     why="The galactic poles are defined at 1950 (12:49, +27:24), so other "
                         "years are precessed there first. A line with no year is 1950's: "
                         "J2000 coordinates need the 2000 written after them.")]

    def execute(self, params: GalacticParams) -> TaskResult:
        from ..core import asttools, images, iraffmt
        from .astutil import scan_doubles

        hms, dms, year = (iraffmt.Format(f) for f in ("%13.2h", "%12.1h", "%8.2f"))
        lon, lat = iraffmt.Format("%13.4f"), iraffmt.Format("%9.4f")
        lines, warnings, undated = [], [], 0
        back = params.in_coords == "galactic"
        for name in [word for item in params.input for word in images.split_list(item)]:
            if name == "STDIN":
                text = sys.stdin.read()
            else:
                if not Path(name).is_file():
                    advice.fail(f"Cannot open file ({name})", "check the name of the list",
                                FileNotFoundError)
                text = Path(name).read_text(errors="replace", encoding="utf-8")
            for line in text.splitlines():
                values = scan_doubles(line)
                if len(values) < 2:
                    warnings.append(advice.warn(
                        "Bad entry in coordinate list",
                        f"a line is two numbers and the year, separated by blanks, not "
                        f"'{line[:60]}'"))
                    continue
                undated += len(values) == 2
                a, b, epoch = *values[:2], values[2] if len(values) > 2 else 1950.0
                if back:
                    ra, dec = asttools.from_galactic(a, b, epoch)
                    given, found = f"{lon(a)} {lat(b)}", f"{hms(ra)} {dms(dec)} {year(epoch)}"
                else:
                    lii, bii = asttools.galactic(a, b, epoch)
                    given, found = f"{hms(a)} {dms(b)} {year(epoch)}", f"{lon(lii)} {lat(bii)}"
                lines.append((given if params.print_coords else "") + found)
        if undated:
            warnings.append(advice.note(f"{undated} lines had no year and were taken as 1950",
                                        "write 2000 after the coordinates if they are J2000"))
        return TaskResult(data={"coordinates": len(lines)}, stdout=lines, warnings=warnings,
                          steps=self.plan(params))


# ----------------------------------------------------------------- gratings


class GratingsParams(TaskParams):
    echelle: bool = Field(False, description="An echelle: when the incidence angle is what "
                                             "is missing, take the one over the blaze.")
    f: float | None = Field(590.0, description="Focal length, mm; INDEF for what is to be "
                                               "found, here and below.")
    gmm: float | None = Field(226.0, description="Grooves per mm.")
    blaze: float | None = Field(4.5, description="Blaze angle, degrees.")
    theta: float | None = Field(-10.5, description="Angle of incidence, degrees; over 180, "
                                                   "360 less the angle from the blaze.")
    order: int | None = Field(1, description="Order.")
    wavelength: float | None = Field(None, description="Wavelength at the blaze, "
                                                       "Angstroms.")
    dispersion: float | None = Field(None, description="Dispersion at the blaze, "
                                                       "Angstroms/mm.")


@register
class Gratings(Task[GratingsParams]):
    """IRAF's gratings: the parameters of a spectrograph's grating that are not given,
    from those that are. Any two of the seven may be missing."""

    name = "gratings"
    package = "astutil"
    description = "Work out the parameters of a grating from the others."
    Params = GratingsParams

    def plan(self, params: GratingsParams) -> list[Step]:
        missing = [name for name in ("f", "gmm", "blaze", "theta", "order", "wavelength",
                                     "dispersion") if getattr(params, name) is None]
        return [Step("compute", f"{', '.join(missing) or 'nothing missing'}",
                     why="Two equations tie the seven: m w g = sin(theta) + sin(2 blaze - "
                         "theta), the light at the blaze, and dispersion = cos(2 blaze - "
                         "theta) / (f m g). So two can be found from the other five. With "
                         "one or none missing, the wavelength and dispersion are worked "
                         "out again from the rest, whatever was given for them.")]

    def execute(self, params: GratingsParams) -> TaskResult:
        import numpy as np

        from ..core import artspec, iraffmt

        warnings = []
        given = artspec.Grating(params.f, params.gmm, params.blaze, params.theta,
                                params.order, params.wavelength, params.dispersion)
        try:
            values = artspec.gratings(given, params.echelle)
        except artspec.GratingError as error:
            values = error.args[1]
            warnings.append(advice.warn(error.args[0], _FIX[error.args[0]]))
        names = ("f", "gmm", "blaze", "theta", "order", "wavelength", "dispersion")
        found = dict(zip(names, values, strict=True))
        text = {name: "INDEF" if v is None else str(int(v)) if name == "order" else
                iraffmt.g(float(np.float32(v))) for name, v in found.items()}
        lines = ["Grating parameters:",
                 f"  Focal length = {text['f']} mm",
                 f"  Grating = {text['gmm']} grooves/mm",
                 f"  Blaze angle = {text['blaze']} degrees",
                 f"  Incidence angle = {text['theta']} degrees",
                 f"  Order = {text['order']}",
                 f"  Blaze wavelength = {text['wavelength']} Angstroms",
                 f"  Blaze dispersion = {text['dispersion']} Angstroms/mm"]
        for name in ("wavelength", "dispersion"):
            was, now = getattr(params, name), found[name]
            if not warnings and was is not None and now is not None and \
                    abs(was - now) > 1e-3 * abs(now):
                warnings.append(advice.note(
                    f"the {name} given, {was:g}, is not what the others make, {float(now):g}",
                    f"give --{name} INDEF to have it worked out, or INDEF to the one that "
                    "is not known"))
        return TaskResult(data={k: None if v is None else
                                int(v) if k == "order" else float(v)
                                for k, v in found.items()},
                          stdout=lines, warnings=warnings, steps=self.plan(params))


_FIX = {
    "Insufficient information to determine grating parameters":
        "at most two may be INDEF, and the angles cannot both be 0",
    "Impossible combination of grating parameters":
        "no angle gives that light: check the order, the grooves and the wavelength",
}


# ------------------------------------------------------------------ ccdtime


class CcdtimeParams(TaskParams):
    telescope: str = Field("?", description="Telescope, by its name in the table; ? lists "
                                            "them.", json_schema_extra={"positional": True})
    detector: str = Field("?", description="Detector, by its name in the table; ? lists "
                                           "them.", json_schema_extra={"positional": True})
    time: float | None = Field(None, description="Exposure, seconds. Two of time, magnitude "
                                                 "and snr give the third; with the three, "
                                                 "each pair.")
    magnitude: float | None = Field(20.0, description="Magnitude of the star; INDEF to "
                                                      "find it.")
    snr: float | None = Field(10.0, description="Signal to noise; INDEF to find it.")
    database: str = Field("kpno", description="The table: kpno, ctio, or a file of your own "
                                              "in the same format.")
    sum: int = Field(1, ge=1, description="On-chip binning, pixels a side.")
    seeing: float = Field(1.5, ge=0.001, le=10.0, description="Seeing, arc seconds.")
    airmass: float = Field(1.2, ge=1.0, description="Airmass.")
    phase: float = Field(0.0, ge=0.0, le=28.0, description="The Moon's age, days: 0 new, "
                                                           "14 full.")
    f1: str = Field("U", description="A filter, or several separated by commas; ? lists "
                                     "them.")
    f2: str = Field("B", description="More filters.")
    f3: str = Field("V", description="More filters.")
    f4: str = Field("R", description="More filters.")
    f5: str = Field("I", description="More filters.")


@register
class Ccdtime(Task[CcdtimeParams]):
    """IRAF's ccdtime: the time, the magnitude or the signal to noise of a star's image,
    for the telescopes, detectors and filters of IRAF's tables or your own, printed as
    it prints them."""

    name = "ccdtime"
    package = "astutil"
    description = "Exposure time, magnitude or signal to noise for a CCD."
    Params = CcdtimeParams

    def plan(self, params: CcdtimeParams) -> list[Step]:
        given = [f"{name} {value:g}" for name, value in (
            ("time", params.time), ("magnitude", params.magnitude), ("snr", params.snr))
            if value is not None]
        return [Step("compute", f"{params.telescope}, {params.detector}: {', '.join(given)}",
                     why="The noise is the star's own, the sky's in the pixels under it, the "
                         "dark's and the readout's. A faint star is lost in the sky, and "
                         "there one half as bright takes four times as long; a bright "
                         "one takes twice.")]

    def execute(self, params: CcdtimeParams) -> TaskResult:
        from ..core import ccdtime

        for name, value, low, high in (("time", params.time, 0.0, 100000.0),
                                       ("SNR", params.snr, 0.0, 100000.0),
                                       ("magnitude", params.magnitude, -40.0, 40.0)):
            if value is not None and not (low <= value <= high and (
                    value > 0 or name == "magnitude")):
                advice.fail(f"Requested {name} must be greater than {low:g} and less than "
                            f"{high:g}", "INDEF is what asks for it to be found")
        if [params.time, params.magnitude, params.snr].count(None) > 1:
            advice.fail("At least two of time, magnitude, and snr must be specified",
                        "leave INDEF only the one to find")
        shown, path = ccdtime.database(params.database)
        if not path.is_file():
            advice.fail(f"Cannot open file ({params.database})",
                        "use kpno, ctio, or the name of a file in their format",
                        FileNotFoundError)
        steps = self.plan(params)
        listed = []
        filters = [f for text in (params.f1, params.f2, params.f3, params.f4, params.f5)
                   for f in text.replace(" ", "").split(",") if f]
        for kind, name in (("telescope", params.telescope), ("detector", params.detector)):
            if name.strip().startswith("?"):
                listed += self._list(ccdtime, shown, path, kind)
        if not listed and any(f.startswith("?") for f in filters):
            listed = self._list(ccdtime, shown, path, "filter")
        if listed:
            return TaskResult(stdout=listed, steps=steps)
        try:
            s = ccdtime.setup(path, params.telescope, params.detector, filters, params.sum,
                              params.seeing, params.airmass, params.phase)
        except ccdtime.DatabaseError as error:
            advice.fail(str(error), "a ? in its place lists what the table has; filters go "
                                    "in their own case, V and not v")
        known = {r.filter for r in s.rates}
        warnings = [advice.warn(f"filter {f} is not in {shown}", "--f1 ? lists the filters")
                    for f in filters if f not in known]
        if not s.rates:
            return TaskResult(stdout=[], steps=steps, warnings=warnings)
        blocks = []
        if params.magnitude is not None and params.snr is not None:
            blocks.append(ccdtime.times(s, params.magnitude, params.snr))
        if params.time is not None and params.snr is not None:
            blocks.append(ccdtime.magnitudes(s, params.time, params.snr))
        if params.time is not None and params.magnitude is not None:
            blocks.append(ccdtime.ratios(s, params.time, params.magnitude))
        text = ccdtime.table(shown, params.telescope, params.detector, params.sum,
                             params.seeing, params.airmass, params.phase, s, blocks)
        rows = [{"filter": r.filter, "time": float(r.time), "magnitude": float(r.magnitude),
                 "snr": float(r.snr), "star": float(r.star), "sky": float(r.sky)}
                for block in blocks for r in block]
        return TaskResult(data={"rows": rows}, stdout=text.splitlines(), steps=steps,
                          warnings=warnings)

    @staticmethod
    def _list(ccdtime, shown: str, path: Path, kind: str) -> list[str]:
        return [f"Entries for {kind} in database {shown}:",
                *(f"\t{name}" for name in ccdtime.names(path, kind))]
