"""The psf task in batch: t_psf.x's loop for one image, dp_updatepsf, dp_writepsf,
dp_wplist and dp_wneistars -- what IRAF's psf does with interactive = no.

Returns the messages IRAF prints (verbose = yes) as lines, so the task can show them
and a test can hold them to IRAF's.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import getpass
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..iraffmt import printf
from . import photlist, text
from .profile import (
    FCTN_GAUSS,
    FCTN_LORENTZ,
    FCTN_MOFFAT15,
    FCTN_MOFFAT25,
    FCTN_PENNY1,
    FCTN_PENNY2,
)
from .psf import DaoPars, PsfBuilder, PSFError, Result

f32 = np.float32


def g(value) -> str:
    """IRAF's %g of a REAL."""
    return printf(float(value), "g", 7)


def listpars(r: Result) -> list[str]:
    """dp_listpars."""
    p = r.pars
    out = ["", "Analytic PSF fit ",
           f"    Function: {r.function}  X: {g(r.psfx)}  Y: {g(r.psfy)}  Height: "
           f"{g(r.height)}  Psfmag: {g(r.psfmag)}"]
    if r.code == FCTN_GAUSS:
        out.append(f"    Par1: {g(p[0])}  Par2: {g(p[1])}")
    elif r.code in (FCTN_MOFFAT15, FCTN_MOFFAT25):
        beta = 1.5 if r.code == FCTN_MOFFAT15 else 2.5
        out.append(f"    Par1: {g(p[0])}  Par2: {g(p[1])}  XYterm: {g(p[2])}  "
                   f"Moffat: {g(beta)}")
    elif r.code == FCTN_PENNY1:
        out.append(f"    Par1: {g(p[0])}  Par2: {g(p[1])}  Par3: {g(p[2])}  Par4: {g(p[3])}")
    elif r.code == FCTN_PENNY2:
        out.append(f"    Par1: {g(p[0])}  Par2: {g(p[1])}  Par3: {g(p[2])}  Par4: {g(p[3])}"
                   f"  Par5: {g(p[4])}")
    elif r.code == FCTN_LORENTZ:
        out.append(f"    Par1: {g(p[0])}  Par2: {g(p[1])}  Par3: {g(p[2])}")
    return out


@dataclass
class PsfRun:
    result: Result | None
    messages: list[str] = field(default_factory=list)
    outputs: list[Path] = field(default_factory=list)
    nstars: int = 0
    npsf: int = 0
    error: str = ""


def psf_cards(r: Result, b: PsfBuilder, names: dict, pars: DaoPars) -> list[str]:
    """dp_widpars, dp_wfuncpars, dp_wstars: the PSF image's header."""
    now = time.localtime()
    c = [text.str_card("OBJECT", f"PSF for image: {names['image_given']}"),
         text.str_card("IRAF", "harwood"), text.str_card("HOST", platform.node()),
         text.str_card("USER", getpass.getuser()),
         text.str_card("DATE", time.strftime("%Y-%m-%d", now)),
         text.str_card("TIME", time.strftime("%H:%M:%S", now)),
         text.str_card("PACKAGE", "daophot"), text.str_card("TASK", "psf"),
         text.str_card("IMAGE", text.name(names["image"])),
         text.str_card("PHOTFILE", text.name(names["photfile"])),
         text.str_card("PSTFILE", text.name(names.get("pstfile") or "")),
         text.str_card("PSFIMAGE", text.name(names["psfimage_given"])),
         text.str_card("OPSTFILE", text.name(names["opstfile"])),
         text.str_card("GRPSFILE", text.name(names["groupfile"])),
         text.real_card("SCALE", pars.scale),
         text.real_card("PSFRAD", f32(r.psfrad * f32(pars.scale)) if r.lut.size
                        else f32(pars.psfrad)),
         text.real_card("FITRAD", pars.fitrad),
         text.real_card("DATAMIN", pars.datamin), text.real_card("DATAMAX", pars.datamax),
         text.int_card("NCLEAN", pars.nclean), text.bool_card("USESAT", pars.saturated),
         text.str_card("FUNCTION", r.function), text.real_card("PSFX", r.psfx),
         text.real_card("PSFY", r.psfy), text.real_card("PSFHEIGH", r.height),
         text.real_card("PSFMAG", r.psfmag)]
    moffat = {FCTN_MOFFAT25: 2.5, FCTN_MOFFAT15: 1.5}.get(r.code)
    c.append(text.int_card("NPARS", r.npars + (1 if moffat else 0)))
    for i in range(r.npars):
        c.append(text.real_card(f"PAR{i + 1}", r.pars[i]))
    if moffat:
        c.append(text.real_card(f"PAR{r.npars + 1}", moffat))
    c += [text.int_card("VARORDER", pars.varorder), text.bool_card("FEXPAND", pars.fexpand),
          text.int_card("NPSFSTAR", len(b.stars))]
    for i in range(len(b.stars)):
        c += [text.int_card(f"ID{i + 1}", b.ap.id[i]), text.real_card(f"X{i + 1}", b.ap.x[i]),
              text.real_card(f"Y{i + 1}", b.ap.y[i]),
              text.real_card(f"MAG{i + 1}", b.ap.mag[i])]
    return c


def run(image: np.ndarray, names: dict, pars: DaoPars, matchbyid: bool = True,
        observed: dict | None = None, overwrite: bool = False,
        stars: list | None = None) -> PsfRun:
    """psf for one image. `names`: image, image_given, photfile, pstfile (or None),
    psfimage (the FITS path written), psfimage_given (the name typed, which the files
    record), psfname (the file, as the message names it), opstfile, groupfile; and the
    *_given form of each file name, as the messages and the #K cards print it.
    `stars`, when given, is the PSF star list itself, [(id, x, y, mag)], in place of
    reading pstfile."""
    observed = observed or {}
    phot = photlist.read(names["photfile"])
    out = PsfRun(None, nstars=len(phot))
    say = out.messages
    say += ["", f"Computing PSF for image: {names['image_given']}",
            f"{len(phot)} stars read from {names['photfile_given']}", ""]
    b = PsfBuilder(image, phot, pars)
    if stars is None and names.get("pstfile"):
        pst = photlist.read(names["pstfile"])
        stars = [(int(pst.id[i]), pst.x[i], pst.y[i], pst.mag[i]) for i in range(len(pst))]
    if stars is not None:
        for idno, x, y, mag in stars:
            if idno <= 0:
                continue
            if matchbyid:
                b.addstar(x, y, mag, idno)
            else:
                b.addstar(x, y, None, 0)
        say += b.messages
        b.messages = []
        if names.get("pstfile"):
            say += ["", f"{len(b.stars)} PSF stars read from {names['pstfile_given']}", ""]
    out.npsf = len(b.stars)
    if len(b.stars) == 0:
        say.append("Warning: The PSF star list is undefined")
        out.error = "The PSF star list is undefined"
        return out
    r = _fit(b, out)
    if r is None:
        return out
    _write(out, r, b, names, pars, observed, overwrite)
    return out


def _fit(b: PsfBuilder, out: PsfRun):
    """dp_fitpsf and its messages: the Result, or None with out.error set."""
    say = out.messages
    try:
        r = b.fit()
    except PSFError as e:
        say += b.messages
        b.messages = []
        if len(b.funclist) > 1 or b.funclist[0] == "auto":
            say += _tried(b.tried)
        say.append(str(e))
        out.error = str(e)
        return None
    say += b.messages
    b.messages = []
    if len(b.funclist) > 1 or b.funclist[0] == "auto":
        say += _tried(r.tried)
        say.append(f"Best fitting function is {r.function}")
        say += listpars(r)
    else:
        say += ["", f"Fitting function {r.function}    norm scatter: {g(r.sigana)}"]
        say += listpars(r)
    say += b.satmessages
    b.satmessages = []
    if r.lut.size:
        say += ["", f"Computed {r.nvltable + r.nfextable} lookup table(s)"]
    out.result = r
    out.error = ""
    return r


def _write(out: PsfRun, r: Result, b: PsfBuilder, names: dict, pars: DaoPars,
           observed: dict, overwrite: bool) -> None:
    """dp_writepsf, dp_wplist, dp_wneistars and dp_updatepsf's lines."""
    say = out.messages
    out.outputs = [text.write_psf_image(names["psfimage"], r.lut,
                                        psf_cards(r, b, names, pars), overwrite)]
    psfrad_scale = f32(r.psfrad * f32(pars.scale)) if r.lut.size else f32(pars.psfrad)
    head = text.psf_grppars(names, pars.scale, psfrad_scale, pars.fitrad, observed)
    pso = head + text.banner(text.PS_BANNER)
    for i in range(len(b.stars)):
        pso += text.ps_row(b.ap.id[i], b.ap.x[i], b.ap.y[i], b.ap.mag[i], b.ap.sky[i])
    Path(names["opstfile"]).write_text(pso, encoding="utf-8")
    out.outputs.append(Path(names["opstfile"]))
    psg = ""
    for group, (p, n1, n2) in enumerate(b.neighbour_groups(), start=1):
        if group == 1:
            psg += head + text.banner(text.PGR_BANNER)
        for i in [p] + list(range(n1, n2 + 1)):
            psg += text.pgr_row(b.ap.id[i], group, b.ap.x[i], b.ap.y[i], b.ap.mag[i],
                                b.ap.sky[i])
    Path(names["groupfile"]).write_text(psg, encoding="utf-8")
    out.outputs.append(Path(names["groupfile"]))
    say += ["", f"Writing PSF image {names['psfname']}",
            f"Writing output PSF star list {names['opstfile_given']}",
            f"Writing output PSF star group file {names['groupfile_given']}"]


# ------------------------------------------------------------ the cursor commands

def read_cursor(path) -> list[tuple]:
    """An image cursor file as clgcur reads it: 'x y wcs key [command]', or a key (or
    ':command') alone, the position then undefined. (x, y, key, command)."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        words = stripped.split(None, 3)
        try:
            x, y = float(words[0]), float(words[1])
            rest = words[3] if len(words) > 3 else ""
        except (ValueError, IndexError):
            x = y = None
            rest = stripped
        rest = {"\\040": " ", "\\40": " "}.get(rest, rest)
        if not rest:
            continue
        key = rest[0]
        rows.append((x, y, key, rest[1:] if key == ":" else ""))
    return rows


_PCOLON = ("psfimage", "groupfile", "function", "varorder", "fexpand", "psfrad",
           "fitrad", "nclean", "saturated", "matchrad", "scale", "fwhmpsf", "datamin",
           "datamax")


def commands(image: np.ndarray, names: dict, pars: DaoPars, cursor: list,
             matchbyid: bool = True, observed: dict | None = None,
             overwrite: bool = False) -> PsfRun:
    """psf driven by a cursor file (IRAF's icommands): t_psf.x with dp_mkpsf's loop,
    not interactive and without plots. As in IRAF in this mode, d, s and r answer
    'saved by user' and leave the list alone (dp_delstar and dp_subpsf delete only
    after the plot asks), and l and p do nothing. The PSF is fitted, written and
    removed (when never written) as the keys say."""
    import copy

    observed = observed or {}
    pars = copy.copy(pars)
    phot = photlist.read(names["photfile"])
    out = PsfRun(None, nstars=len(phot))
    say = out.messages
    say += ["", f"Computing PSF for image: {names['image_given']}",
            f"{len(phot)} stars read from {names['photfile_given']}", ""]
    b = PsfBuilder(image, phot, pars)
    if names.get("pstfile"):
        pst = photlist.read(names["pstfile"])
        for i in range(len(pst)):
            if int(pst.id[i]) <= 0:
                continue
            if matchbyid:
                b.addstar(pst.x[i], pst.y[i], pst.mag[i], int(pst.id[i]))
            else:
                b.addstar(pst.x[i], pst.y[i], None, 0)
        say += b.messages
        b.messages = []
        say += ["", f"{len(b.stars)} PSF stars read from {names['pstfile_given']}", ""]
    new = len(b.stars) == 0
    computed = written = False
    r = None

    def refit(readd):
        nonlocal b, new
        if readd and len(b.stars) > 0:
            ids = [int(b.ap.id[i]) for i in range(len(b.stars))]
            b = PsfBuilder(image, b.ap, pars)
            for idn in ids:
                if b.addstar(None, None, None, idn):
                    new = False
            b.messages = []
        if new:
            say.append("The PSF star list is empty")
            return None
        b.sync()
        return _fit(b, out)

    def update():
        nonlocal r, computed, written
        if new:
            say.append("Warning: The PSF star list is undefined")
            return False
        if not computed:
            r = refit(False)
            if r is None:
                return False
        elif written:
            return False
        _write(out, r, b, names, pars, observed, overwrite)
        computed = written = True
        return True

    def by_cursor(x, y, idnum, verb):
        """dp_delstar / dp_subpsf without plots: found, then kept."""
        if idnum == 0 and (x is None or x < 1.0 or x > b.ncols or y < 1.0 or y > b.nrows):
            say.append(f"Star at {_g(x)},{_g(y)} is outside the image")
            return
        starnum, i = b._idstar(idnum) if idnum else b._locstar(x, y)
        if starnum == 0:
            say.append(f"Star {idnum} not found in the photometry file" if idnum > 0
                       else f"Star at {_g(x)},{_g(y)}{verb} not found in the photometry "
                            "file")
        elif starnum < 0 or starnum > len(b.stars):
            say.append(f"Star {int(b.ap.id[i])} not found in the PSF star list")
        else:
            say.append(f"PSF star {int(b.ap.id[i])} saved by user")

    def add(x, y, idnum):
        nonlocal new, computed, written
        if idnum == 0 and x is None:
            return
        b.sync()
        ok = b.addstar(x, y, None, idnum)
        say.extend(b.messages)
        b.messages = []
        if ok:
            new = False
            computed = written = False

    for x, y, key, cmd in cursor:
        if key == "q":
            update()
            break
        if key == "a":
            add(x, y, 0)
        elif key == "d":
            by_cursor(x, y, 0, "")
        elif key == "s":
            if new:
                say.append("The PSF star list is empty")
            elif not computed:
                say.append("The PSF is not uptodate")
            else:
                by_cursor(x, y, 0, " ")
        elif key == "f":
            r = refit(len(b.stars) > 0 and (new or computed))
            computed = r is not None
        elif key == "r":
            if new:
                say.append("The PSF star list is empty")
            elif not computed:
                say.append("The PSF is not uptodate")
            else:
                for i in range(len(b.stars)):
                    say.append(f"PSF star {int(b.ap.id[i])} saved by user")
        elif key == "z":
            for p in (names["psfimage"], names["opstfile"], names["groupfile"]):
                Path(p).unlink(missing_ok=True)
            out.outputs = []
            b = PsfBuilder(image, b.ap, pars)
            new, computed, written = True, False, False
        elif key == "w":
            update()
        elif key in ("l", "p", "?"):
            pass
        elif key == ":":
            words = cmd.split()
            if not words:
                continue
            head, arg = words[0], (words[1] if len(words) > 1 else None)
            if head[0] in "asdp" and len(head) == 1:
                idnum = int(arg) if arg and arg.lstrip("-").isdigit() else 0
                if head == "a":
                    add(x, y, idnum)
                elif head == "d":
                    by_cursor(x, y, idnum, "")
                elif head == "s":
                    if not computed:
                        say.append("The PSF has not been fit")
                    else:
                        by_cursor(x, y, idnum, " ")
                continue
            state = _pcolon(pars, head, words[1:], say, names)
            if state == "refit":
                computed = written = False
            elif state == "new":
                new, computed, written = True, False, False
        else:
            say.append("Unknown keystroke command")
    out.npsf = len(b.stars)
    if not written:
        for p in (names["psfimage"], names["opstfile"], names["groupfile"]):
            Path(p).unlink(missing_ok=True)
        out.outputs = []
        out.result = None
        if not out.error:
            out.error = "The PSF was not written"
    return out


def _g(value) -> str:
    return "INDEF" if value is None else g(value)


def _pcolon(pars: DaoPars, head: str, args: list, say: list, names: dict):
    """dp_pcolon for the parameters (the file names stay those of the task: a new
    name for them is refused)."""
    match = [c for c in _PCOLON if c.startswith(head)]
    if head in _PCOLON:
        match = [head]
    if len(match) != 1:
        say.append("Unknown or ambiguous colon command\a")
        return None
    name = match[0]
    if name in ("psfimage", "groupfile"):
        if not args:
            say.append(f"psfim = {names['psfname']}  opstfile = {names['opstfile_given']}  "
                       f"grpfile = {names['groupfile_given']}")
        return None
    units = {"psfrad": " scale units", "fitrad": " scale units", "matchrad": " scale units",
             "fwhmpsf": " scale units", "scale": " units per pixel", "datamin": " counts",
             "datamax": " counts"}
    if not args:
        v = getattr(pars, name, None)
        if name == "function":
            say.append(f"function = {pars.function}")
        elif name in ("saturated", "fexpand"):
            say.append(f"{name} = {'yes' if v else 'no'}")
        elif name in ("varorder", "nclean"):
            say.append(f"{name} = {v}")
        else:
            say.append(f"{name} = {'INDEF' if v is None else g(v)}{units[name]}")
        return None
    a = args[0]
    try:
        if name == "function":
            pars.function = a
            return "refit"
        if name in ("saturated", "fexpand"):
            if name == "saturated":
                pars.saturated = a.lower() in ("yes", "y", "true")
            return "refit"
        if name in ("varorder", "nclean"):
            iv = int(a)
            if (name == "varorder" and -1 <= iv <= 2) or (name == "nclean" and iv >= 0):
                setattr(pars, name, iv)
                return "refit"
            return None
        v = None if a.upper() == "INDEF" else float(a)
        setattr(pars, name, v)
    except ValueError:
        return None
    if name in ("fitrad", "scale", "datamin", "datamax"):
        return "new"
    if name == "matchrad":
        return None
    return "refit"


def _tried(tried) -> list[str]:
    """dp_ifitana's lines, which it prints whether verbose or not."""
    return [f"Trying function {name} norm scatter = " + ("error" if sig is None else g(sig))
            for name, sig in tried]
