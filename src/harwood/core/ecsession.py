"""ecidentify's interactive half: the keys, the graphs, the colon commands, and ecffit's.

From noao/onedspec/ecidentify (ecidentify, ecgraph, ecmark, eccolon, ecshow, eclog) and
its ecffit (ecffit, ecfcolon, ecfgraph, ecfgdata, ecfnearest, ecftitle). The arithmetic is
core.ecidentify's. As in `identifysession`, which this is a variety of, nothing here knows
about a screen: a key is a method call and what IRAF would print goes to `stdout`.

One order is on the screen, j, k and o go to others, and the features, the fit and the
shift are those of all of them. A shift in wavelength is a shift in order * wavelength, so
s, x and g move each order by its share.

Where IRAF is wrong and harwood is not: y leaves out the peaks that are features already,
but IRAF looks for them among the features of every order, so a line of this one is lost
when another order has one at the same pixel; here only this order's count. And ecffit's
:show prints the high rejection limit where the number of points rejected goes, and no
limit.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
import time

import numpy as np

from . import iraffmt
from .ecidentify import EcfitError, Echelle, EchelleRecord, find_peaks, recentred
from .gsurfit import GsurfitError
from .gtools import DRAWN, GTools, span
from .icfitsession import Graph as FitGraph
from .identifysession import (
    PAN,
    ZOOM,
    Graph,
    IdentifySession,
    Tick,
    _d,
    _five,
    _g,
    _number,
    _seven3,
    _strdic,
)

f32 = np.float32
#: The viewport of ecffit's graph in NDC, as glabax leaves it (measured in its metacode):
#: what the nearest point is measured in.
VIEWPORT = (0.725, 0.7354)

#: The keys, as the panel and `?` list them (ecidentify.key).
HELP = [
    ("m", "mark the line at the cursor, then type its coordinate"),
    ("f", "fit every order together: ecffit's keys, until its q"),
    ("l", "the list's lines, in every order"),
    ("j", "the previous order"),
    ("k", "the next order"),
    ("o", "the aperture typed"),
    ("y", "every peak of this order"),
    ("d", "delete the nearest feature"),
    ("c", "centre the nearest feature again"),
    ("a", "all, for the c or d that follows"),
    ("u", "the user coordinate of this feature"),
    ("t", "move this feature to the cursor"),
    (".", "go to the nearest feature"),
    (" ", "go to the nearest feature"),
    ("+", "the next feature"),
    ("n", "the next feature"),
    ("-", "the previous feature"),
    ("g", "a shift to the user coordinates"),
    ("s", "a shift: the cursor is at the coordinate typed"),
    ("x", "a shift by correlating the features with the peaks"),
    ("i", "start again: no features, no fit"),
    ("z", "zoom on this feature"),
    ("p", "pan: the whole order"),
    ("r", "redraw"),
    ("w", "window, then a key: a b c d e f g j k l m n p r t u x y z ?"),
    ("?", "these keys"),
    (":", "show, features, image, read, write, database, coordlist, match, maxfeatures, "
          "minsep, zwidth, labels, fwidth, ftype, cradius, threshold"),
    ("q", "finish"),
]

#: ecffit.key
FIT_HELP = [
    ("f", "fit, finding the order offset too"),
    ("o", "fit with the order offset typed"),
    ("d", "delete the nearest point"),
    ("u", "undelete the nearest deleted point"),
    ("x", "what x is, then a key: p pixel, o order, w wavelength, r residual, v velocity"),
    ("y", "what y is, then the same keys"),
    ("c", "the point nearest the cursor"),
    ("r", "redraw"),
    ("w", "window, then a key: a b c d e f g j k l m n p r t u x y z ?"),
    ("?", "these keys"),
    (":", "show, function, xorder, yorder, niterate, lowreject, highreject"),
    ("q", "back to the spectrum, with this fit"),
]

_CMDS = ("show", "features", "image", "database", "read", "write", "coordlist", "match",
         "maxfeatures", "minsep", "zwidth", "labels", "fwidth", "ftype", "cradius",
         "threshold")
_LABELS = ("none", "index", "pixel", "user")
_FTYPES = ("emission", "absorption")
_AXES = {"p": "Pixel", "o": "Order", "w": "Wavelength", "r": "Residual", "v": "Velocity"}
_FITCMDS = ("show", "function", "xorder", "yorder", "niterate", "lowreject", "highreject")


def _sixth(value) -> str:
    """%6g, whose precision is IRAF's default."""
    return iraffmt.g(float(value)).rjust(6)


class EcfitSession:
    """ecf_fit: the points of every order, and the keys that change them. It speaks as
    IcfitSession does, so that the same panel shows it."""

    help = FIT_HELP

    def __init__(self, ecf, x, y, z, fixed: bool = False, axes: list[str] | None = None):
        self.ecf, self.fixed = ecf, fixed
        self.x, self.y, self.z = (np.asarray(v, dtype=float) for v in (x, y, z))
        self.userwts = np.ones(self.x.size)     #: wd: 0 deleted
        self.wts = self.userwts.copy()          #: wd1: 0 rejected as well
        self.resid = np.zeros(self.x.size)
        self.axes = axes if axes is not None else ["p", "r"]
        self.gt = GTools()
        self.gt.set_type("mark")
        self.window = (0.0, 1.0, 0.0, 1.0)
        self.stdout = self.stderr = self._new = ""
        self.state, self.prompt, self.pending = "fit", "", ""
        self._corner = (0.0, 0.0)
        self._which = 0
        self.newgraph, self.done = True, False
        self.error: Exception | None = None
        self._stale = False
        self._fit(fixed)

    @property
    def stale(self) -> bool:
        return self._stale

    def _print(self, text: str) -> None:
        self.stdout += text
        self._new += text

    def take(self) -> str:
        new, self._new = self._new, ""
        return new

    def _fit(self, fixed: bool) -> None:
        self.ecf.said = ""
        try:
            self.resid, self.wts = self.ecf.fit(self.x, self.y, self.z, self.userwts, fixed)
        except (EcfitError, GsurfitError) as error:
            # ecf_fit is left by its error, to the key f of ecidentify
            self.error, self.done = error, True
            return
        self.stderr += self.ecf.said
        self._new += self.ecf.said
        self.newgraph, self._stale = True, False

    def _values(self, kind: str) -> np.ndarray:
        """ecf_gdata."""
        values = {"p": self.x, "o": self.y, "w": self.z, "r": self.resid}.get(kind)
        if values is None:
            values = self.resid / self.z * 300000.0
        return values.astype(f32).astype(float)

    def key(self, key: str, x: float = 0.0, y: float = 0.0, scale=None,
            rest: str = "") -> None:
        if self.pending:
            self._window_key(key, x, y)
            return
        if self.state == "second":
            self.state, self.prompt = "fit", ""
            if key == self.axes[self._which]:
                pass
            elif key in _AXES:
                self.axes[self._which] = key
                for end in ("min", "max"):
                    self.gt.setr("xy"[self._which] + end, None)
                self.newgraph = True
            else:
                self._print("\a")
            return
        if self.state != "fit":
            return
        if key == "?":
            self._print("".join(f"{k}\t{what}\n" for k, what in FIT_HELP))
        elif key == ":":
            self._colon(rest)
        elif key == "f":
            self._fit(self.fixed)
        elif key == "o":
            self.state, self.prompt = "offset", f"Order offset ({self.ecf.offset}): "
            self._print(self.prompt)
        elif key in "xy":
            self._which = "xy".index(key)
            self.state = "second"
            self.prompt = ("Ordinate - " if key == "x" else "Abscissa - ") + \
                "(p)ixel, (o)rder, (w)avelength, (r)esidual, (v)elocity: "
            self._print(self.prompt)
        elif key in "cdu":
            self._point(key, x, y, scale)
        elif key == "r":
            self.newgraph = True
        elif key == "w":
            self.pending = "window"
            self._print("window:")
        elif key == "q":
            self.done = True
        else:
            self._print("\a\n")

    def _point(self, key: str, x: float, y: float, scale) -> None:
        """ecf_nearest: d among those kept, u among those deleted, c any."""
        gt = self.gt
        use = {"c": None, "d": self.userwts != 0, "u": self.userwts == 0}[key]
        found = gt.nearest(*gt.on_screen(*map(self._values, self.axes)), *gt.on_screen(x, y),
                           self.window, VIEWPORT, scale, use)
        if found is None:
            return
        if key == "c":
            pix = iraffmt.printf(float(self.x[found]), "g", 2, width=10, double=True).rjust(10)
            self._print(f"{pix} {int(self.y[found])} {_d(self.z[found])}\n")
            return
        self.wts[found] = self.userwts[found] = 0.0 if key == "d" else 1.0
        self._stale = True

    def _window_key(self, key: str, x: float, y: float) -> None:
        if self.pending == "window" and key == "e":
            self.pending, self._corner = "again", (x, y)
            self._print("again:")
            return
        if self.pending == "again":
            redraw = self.gt.window2(self._corner, (x, y), self.window)
        else:
            said, redraw = self.gt.window1(key, x, y, self.window)
            self._print(said)
        self.pending = ""
        self.newgraph = self.newgraph or redraw

    def answer(self, text: str | None) -> None:
        """The order offset: with it held, whatever was typed, the points are fitted."""
        self.state, self.prompt = "fit", ""
        if text is None:
            return
        value = _number(text.split()[0]) if text.split() else None
        if value is not None:
            self.ecf.offset = int(value)
        self._fit(True)

    def _colon(self, text: str) -> None:
        """ecf_colon, and gtools' /commands."""
        if text.lstrip().startswith("/"):
            out, err, redraw = self.gt.colon(text.lstrip(), self.window)
            self._print(out + err)
            self.newgraph = self.newgraph or redraw
            return
        words = text.split()
        command = _strdic(words[0], _FITCMDS) if words else None
        value = words[1] if len(words) > 1 else None
        ecf = self.ecf
        if command == "show":
            self._print(f"function {ecf.function}\nxorder {ecf.xorder}\nyorder {ecf.yorder}\n"
                        f"niterate {ecf.niterate}\nlowreject {iraffmt.g(ecf.low)}\n"
                        f"highreject {iraffmt.g(ecf.high)}\nnreject {ecf.nreject}\n"
                        f"slope {ecf.slope}\noffset {ecf.offset}\n"
                        f"shift {iraffmt.g(ecf.shift)}\nrms {iraffmt.g(ecf.rms)}\n")
        elif command == "function":
            if value is None:
                self._print(f"function = {ecf.function}\n")
                return
            chosen = _strdic(value, ("chebyshev", "legendre"))
            if chosen is None:
                self._print("Warning: Unknown function type\n")
            else:
                ecf.function, self._stale = chosen, True
        elif command in ("xorder", "yorder", "niterate"):
            number = _number(value)
            if number is None:
                self._print(f"{command} {getattr(ecf, command)}\n")
            else:
                setattr(ecf, command, max(int(number), 0 if command == "niterate" else 1))
                self._stale = True
        elif command in ("lowreject", "highreject"):
            name, number = command.removesuffix("reject"), _number(value)
            if number is None:
                self._print(f"{command} {iraffmt.g(getattr(ecf, name))}\n")
            else:
                setattr(ecf, name, number)
                self._stale = True
        else:
            self._print("Unrecognized or ambiguous command\a")

    def graph(self) -> FitGraph:
        """ecf_graph: a plus for each point, a cross for one deleted, a diamond for one
        the fit rejected."""
        ecf, gt = self.ecf, self.gt
        xs, ys = map(self._values, self.axes)
        kept = self.userwts != 0
        gt.title = "Echelle Dispersion Function Fitting"
        gt.params = (f"Function={ecf.function}, xorder={ecf.xorder}, yorder={ecf.yorder}, "
                     f"slope={ecf.slope}, offset={ecf.offset}, rms={_sixth(ecf.rms)}")
        gt.xlabel, gt.ylabel = (_AXES[a] for a in self.axes)
        self.window = gt.swind(span(xs), span(ys[kept] if kept.any() else ys))
        gone = kept & (self.wts == 0)
        labels = (gt.label("x"), gt.label("y"))
        if gt.transpose:
            labels = labels[::-1]
        none = (np.zeros(0), np.zeros(0))
        block = gt.title_block()
        self.newgraph = False
        return FitGraph("\n".join(block[1:]), block[:1], *labels, self.window, "mark",
                        gt.on_screen(xs[kept & ~gone], ys[kept & ~gone]),
                        gt.on_screen(xs[~kept], ys[~kept]), none,
                        gt.on_screen(xs[gone], ys[gone]), none, size=(gt.xsize, gt.ysize),
                        logs=gt.logs())

    def result(self):
        return self.ecf


class EcSession(IdentifySession):
    """ec_identify on the orders of an image. `read(name, database)` gives a record or
    None; `write(record, name, database)` writes one."""

    help = HELP

    def __init__(self, ec: Echelle, image: str, title: str = "", coordlist: str = "",
                 database: str = "", zwidth: float = 10.0, autowrite: bool = False,
                 read=None, write=None, gt: GTools | None = None, labels: str = "none",
                 axes: list[str] | None = None) -> None:
        self.ec = self.ident = ec       # `ident`, for what is identifysession's
        self.image, self.coordlist, self.database = image, coordlist, database
        self.section = ""
        self.gt = gt or GTools()
        if gt is None:
            self.gt.set_type("line")
        self.title = f"ecidentify {image}: {title}"
        self.zwidth, self.autowrite, self.labels = zwidth, autowrite, labels
        self.read, self.write_record = read, write
        #: What the fit's graph shows, kept as ecffit's common block keeps it.
        self.axes = axes if axes is not None else ["p", "r"]
        self.pending, self._corner = "", (0.0, 0.0)
        self.gtype, self.all = PAN, 0
        self.newgraph, self.newdb = True, False
        self.shift = 0.0
        self.stdout = self.stderr = self._new = ""
        self.state, self.prompt = "keys", ""
        self.done = self.write = False
        self.written: list[str] = []
        self.sub: EcfitSession | None = None
        self.newimage = ""              #: what :image left the session for
        self._cursor = (0.0, 0.0)
        record = read(image, database) if read else None
        if record is not None:
            self._take_record(record)
        elif ec.features or ec.fitted:
            self.newdb = True
        ec.line = 0
        ec.limit()
        self._fitdata()
        ec.fit_features()
        ec.newfeatures = ec.newecf = False
        ec.first()
        self.last = ec.current

    # identifysession's names for what is ec's
    @property
    def features(self):
        return self.ec.features

    @property
    def current(self) -> int:
        return self.ec.current

    @current.setter
    def current(self, value: int) -> None:
        self.ec.current = value

    def _take_record(self, record: EchelleRecord) -> None:
        """ec_dbread."""
        ec, kept = self.ec, self.ec.ecf
        ec.features = record.features
        if record.ecf.surface is None:      # the features and the shift only
            kept.shift, kept.slope = record.ecf.shift, record.ecf.slope
            kept.offset = record.ecf.offset
        else:
            ec.ecf = record.ecf
            ec.newecf = True
        ec.units = record.units or ec.units
        ec.limit()
        ec.current = 1 if ec.features else 0
        ec.newfeatures = self.newgraph = bool(ec.features)

    def _fitdata(self) -> None:
        from .i18n import trf

        ec = self.ec
        ec.update()
        fitted = ec.fitted or ec.lines[ec.line].own is not None
        self.gt.xlabel = "Wavelength" if fitted else ""
        self.gt.xunits = (ec.units or "angstroms").lower() if fitted else ""
        self.advice = ""
        points = sum(f.user is not None and f.used for f in ec.features)
        count = ec.ecf.xorder * ec.ecf.yorder
        if ec.fitted and points <= count:
            self.advice = trf(
                "The surface has {0} coefficients and only {1} lines: it passes through them "
                "all, and its rms says nothing. Mark lines in more orders, or lower :xorder "
                "and :yorder.", count, points)

    def _ask_feature(self, state: str) -> None:
        f = self.features[self.current - 1]
        pix = iraffmt.printf(float(f.pix), "f", 2, width=10).rjust(10)
        self._ask(state, f"{f.ap:3d} {pix} {_d(f.fit)} ({_d(f.user)}): ")

    # --------------------------------------------------------------- the keys

    def key(self, key: str, x: float = 0.0, y: float = 0.0, rest: str = "") -> None:
        if self.sub is not None:
            self.sub.key(key, x, y, rest=rest)
            if self.sub.done:
                self.fit_finished()
            return
        if self.state != "keys":
            return
        if self.pending:
            self._window_key(key, x, y)
            return
        x = float(f32(x))
        self._cursor = (x, y)
        if self.all != 0:
            self.all = (self.all + 1) % 3
        ec, print_it = self.ec, True
        if key == "?":
            self._print("".join(f"{k}\t{what}\n" for k, what in HELP))
        elif key == ":":
            print_it = self._colon(rest)
        elif key in " .":
            if not ec.features:
                self._beep()
            else:
                ec.nearest(x)
        elif key in "-+n":
            found = ec.previous(ec.current) if key == "-" else ec.next(ec.current)
            if found is None:
                self._beep()
            else:
                ec.current = found
        elif key == "a":
            self.all = 1
        elif key == "c":
            print_it = self._centre(x)
        elif key == "d":
            self._delete(x)
        elif key == "f":
            use = ec.ready()
            if use is None:
                self.newgraph = self.newgraph or ec.newecf
            else:
                self._fitted = use
                self.sub = EcfitSession(ec.ecf, [f.pix for f in use], [f.ap for f in use],
                                        [f.user for f in use], axes=self.axes)
                if self.sub.done:
                    self.fit_finished()
                return
        elif key == "g":
            found = ec.doshift()
            if found is not None:
                mean, scatter, count = found
                order = ec.order or 1
                self._print(f"Coordinate shift={_five(mean / order)}, rms="
                            f"{_five(scatter / order) if count > 1 else 'INDEF'}")
                self.newgraph = True
            print_it = False
        elif key == "i":
            ec.ecf.surface, ec.ecf.shift = None, 0.0
            ec.features, ec.current = [], 0
            ec.newecf = ec.newfeatures = self.newgraph = True
        elif key in "jk":
            self._go((ec.line + (1 if key == "k" else -1)) % len(ec.lines))
        elif key == "l":
            print_it = self._list()
        elif key == "m":
            self._mark(x)
            return
        elif key == "o":
            self._ask("aperture", f"Aperture ({ec.ap}): ")
            return
        elif key == "p":
            if self.gtype == PAN:
                self._beep()
            else:
                self.gtype, self.newgraph = PAN, True
        elif key == "q":
            self._finish()
            return
        elif key == "r":
            self.newgraph = True
        elif key == "s":
            self._ask("shift", f"User coordinate ({_d(x)}): ")
            return
        elif key == "x":
            if len(ec.features) > 5:
                self._eprint("Cross correlating features with peaks ...\n")
                self.shift = ec.correlate()
                self._recentre()
                print_it = False
            else:
                self._beep()
        elif key == "t":
            pix = ec.fit_to_pix(x) if ec.current else None
            if pix is None:
                self._beep()
            else:
                feature = ec.features[ec.current - 1]
                feature.pix, feature.fit = pix, ec.fitpt(feature.ap, pix)
                ec.newfeatures = True
        elif key == "u":
            if not ec.current:
                self._beep()
            else:
                self._ask_feature("user")
                return
        elif key == "w":
            self.pending = "window"
            self._print("window:")
            return
        elif key == "y":
            self._peaks()
        elif key == "z":
            if not ec.current:
                self._beep()
            else:
                self.newgraph = self.newgraph or self.gtype == PAN
                self.gtype = ZOOM
                ec.nearest(x)
        else:
            self._beep()
        self._tail(print_it)

    def answer(self, text: str | None) -> None:
        if self.sub is not None:
            self.sub.answer(text)
            if self.sub.done:
                self.fit_finished()
            return
        state, self.state, self.prompt = self.state, "keys", ""
        ec, print_it = self.ec, True
        words = (text or "").split()
        value = _number(words[0]) if words else None
        if state in ("mark", "user"):
            if value is not None:
                feature = ec.features[ec.current - 1]
                feature.user = value if state == "user" else ec.match_line(value, value)
                ec.newfeatures = True
        elif state == "aperture":
            if value is not None and int(value) != ec.ap:
                index = ec.index(int(value))
                if index is None:
                    self._beep()
                else:
                    self._go(index)
        elif state == "shift":
            if text is None:
                self.shift = 0.0
            elif value is not None:
                self.shift = (self._cursor[0] - value) * (ec.order or 1)
            self._recentre()
            print_it = False
        elif state == "write":
            self.write = (not words or words[0].lower().startswith(("y", "t"))
                          or words[0] == "+")
            self.done = True
            return
        self._tail(print_it)

    def _beep(self) -> None:
        self._print("\a\n")

    def _go(self, index: int) -> None:
        self.ec.line = index
        self.newgraph = True
        self.ec.first()

    def _mark(self, x: float) -> None:
        ec = self.ec
        pix = ec.center(ec.fit_to_pix(x))
        if pix is None:
            self._beep()
            self._tail(True)
            return
        fit = ec.fitpt(ec.ap, pix)
        ec.newfeature(ec.ap, pix, fit, fit)
        feature = ec.features[ec.current - 1]
        feature.user = ec.match_line(feature.fit, None)
        self._ask_feature("mark")

    def _centre(self, x: float) -> bool:
        ec = self.ec
        if self.all != 0:
            self._eprint("Recentering features ...\n")
            kept = []
            for feature in ec.features:
                feature.fwidth = ec.fwidth
                pix = ec.center(feature.pix, ec.index(feature.ap), feature.fwidth,
                                feature.ftype)
                if pix is not None:
                    feature.pix, feature.fit = pix, ec.fitpt(feature.ap, pix)
                    kept.append(feature)
            ec.features = kept
            ec.newfeatures = True
            ec.current = min(ec.current, len(kept))
            return True
        if ec.features:
            ec.nearest(x)
        if not ec.features or not ec.current:
            self._beep()
            return True
        feature = ec.features[ec.current - 1]
        pix = ec.center(feature.pix, ftype=feature.ftype)
        if pix is None:
            self._eprint("Centering failed\n")
            return False
        feature.pix, feature.fwidth, feature.fit = pix, ec.fwidth, ec.fitpt(feature.ap, pix)
        ec.newfeatures = True
        return True

    def _delete(self, x: float) -> None:
        ec = self.ec
        if self.all != 0:
            ec.features, ec.current = [], 0
            ec.newfeatures = self.newgraph = True
        elif not ec.features:
            self._beep()
        else:
            ec.nearest(x)
            if ec.current:
                del ec.features[ec.current - 1]
                ec.newfeatures = True
            ec.nearest(x)
            self.last = 0

    def _peaks(self) -> None:
        ec = self.ec
        for peak in find_peaks(ec.lines[ec.line].data, 0.0, int(ec.minsep), 0,
                               ec.maxfeatures, 0.0):
            if any(f.ap == ec.ap and abs(float(peak) - f.pix) < ec.minsep
                   for f in ec.features):
                continue
            pix = ec.center(float(peak))
            if pix is not None:
                fit = ec.fitpt(ec.ap, pix)
                ec.newfeature(ec.ap, pix, fit, ec.match_line(fit, None))

    def _list(self) -> bool:
        """l: with no fit one is made first, if there are the lines for it."""
        ec, print_it = self.ec, True
        if not ec.fitted:
            self._eprint("Doing initial fit ...\n")
            try:
                ec.dofit()
            except (EcfitError, GsurfitError) as error:
                self._eprint(f"Warning: {error}\n")
                self._beep()
                return False
            self.newgraph = self.newgraph or ec.newecf
            self._refresh()
        self._eprint("Searching coordinate list ...\n")
        ec.locate()
        ec.first()
        self.newgraph = self.newgraph or ec.newfeatures
        return print_it

    def fit_finished(self) -> None:
        """The end of ec_dofit, with ecffit's q; or its error, and the fit is gone."""
        ec, sub = self.ec, self.sub
        self._print(sub.take())
        self.sub = None
        if sub.error is not None:
            self._eprint(f"Warning: {sub.error}\n")
            self._beep()
            ec.newecf = self.newgraph = True
            self._tail(False)
            return
        ec.keep(self._fitted, sub.userwts == 0, sub.wts != sub.userwts)
        ec.current = min(ec.current, len(ec.features))
        self.newgraph = True
        self._tail(True)

    def _recentre(self) -> None:
        """The end of s and x."""
        ec, shift, order = self.ec, self.shift, self.ec.order or 1
        ec.newfeatures = ec.newecf = self.newgraph = True
        if not ec.features:
            self._print(f"User coordinate shift={_five(shift / order)}")
            ec.ecf.shift -= shift
            return
        self._eprint("Recentering features ...\n")
        before, held = len(ec.features), ec.current
        kept, pix_shift, z_shift, ec.current = recentred(ec, shift, held)
        ec.features = kept
        if not ec.current:
            ec.first()
        if not kept:
            self._print(f"User coordinate shift={_five(shift / order)}"
                        ", No features found during recentering")
            ec.ecf.shift -= shift
            return
        old = ec.ecf.shift
        ec.doshift()
        ec.fit_features()
        n, rms = len(kept), ec.rms()
        self._print(f"Recentered={n}/{before}, pixel shift="
                    f"{iraffmt.printf(pix_shift / n, 'f', 2)}, "
                    f"user shift={_five((old - ec.ecf.shift) / order)}, "
                    f"z={_seven3(z_shift / n)}, "
                    f"rms={'INDEF' if rms is None else _five(rms)}")

    # ---------------------------------------------------------- after each key

    def _refresh(self) -> None:
        if self.ec.newecf:
            self._fitdata()
            self.ec.fit_features()
            self.ec.newecf = False

    def _tail(self, print_it: bool) -> None:
        ec = self.ec
        if ec.newfeatures or ec.newecf:
            self.newdb = True
        if self.newimage:
            self._finish()
            return
        self._refresh()
        if self.gtype == ZOOM and self.last != ec.current:
            self.newgraph = True
        if self.newgraph and self._batch_graph:
            self.graph()
        if ec.current > 0 and print_it:
            f = ec.features[ec.current - 1]
            pix = iraffmt.printf(float(f.pix), "f", 2, width=10).rjust(10)
            self._print(f"{f.ap} {pix} {_d(f.fit)} {_d(f.user)}\n")
        self.last = ec.current

    def _finish(self) -> None:
        if not self.newdb:
            self.done = True
        elif self.autowrite:
            self.write = self.done = True
        else:
            self._ask("write", "Write feature data to the database (yes)? ")

    def record(self, name: str = "") -> EchelleRecord:
        ec = self.ec
        return EchelleRecord(name or self.image, ec.features, ec.ecf,
                             ec.units or "Angstroms", self.coordlist)

    # ------------------------------------------------------- the colon commands

    def _colon(self, text: str) -> bool:
        """ec_colon: whether the feature is to be printed after."""
        words = text.split()
        if not words:
            self._print("Unrecognized or ambiguous command\a")
            return False
        if text.lstrip().startswith("/"):
            out, err, redraw = self.gt.colon(text.lstrip(), self._window)
            self._print(out)
            self._eprint(err)
            self.newgraph = self.newgraph or redraw
            return True
        command, value = _strdic(words[0], _CMDS), words[1] if len(words) > 1 else None
        number = _number(value)
        ec = self.ec
        if command == "show":
            self._output(self._show_text(), value)
        elif command == "features":
            self._output(self._features_text(), value)
        elif command == "image":
            if value is None:
                self._print(f"image {self.image}\n")
                return False
            self.newimage = value
        elif command == "database":
            if value is None:
                self._print(f"database {self.database}\n")
                return False
            self.database, self.newdb = value, True
        elif command == "read":
            record = self.read(value or self.image, self.database) if self.read else None
            if record is None:
                self._eprint("Warning: Entry not found\n")
                return False
            self._take_record(record)
            self._print(f"ecidentify {value or self.image}\n")
            ec.first()
            return False
        elif command == "write":
            name = value or self.image
            if self.write_record is not None:
                self.write_record(self.record(name), name, self.database)
            self.written.append(name)
            ec.newfeatures = ec.newecf = self.newdb = False
            self._print(f"ecidentify {name}\n")
            return False
        elif command == "coordlist":
            if value is None:
                self._print(f"coordlist {self.coordlist}\n")
                return False
            from . import arc
            from .identify import read_linelist

            try:
                ec.linelist = read_linelist(arc.resolve_linelist(value))
            except (OSError, ValueError) as error:
                self._eprint(f"Warning: {error}\n")
                return False
            self.coordlist = value
        elif command in ("match", "minsep", "fwidth", "cradius", "threshold", "maxfeatures"):
            if number is None:
                now = getattr(ec, command)
                self._print(f"{command} {now if command == 'maxfeatures' else _g(now)}\n")
                return False
            setattr(ec, command, int(number) if command == "maxfeatures" else number)
        elif command == "zwidth":
            if number is None:
                self._print(f"zwidth {_g(self.zwidth)}\n")
                return False
            self.zwidth = number
            self.newgraph = self.newgraph or self.gtype == ZOOM
        elif command == "labels":
            if value is None:
                self._print(f"labels {self.labels}\n")
                return False
            self.labels = _strdic(value, _LABELS) or "none"
        elif command == "ftype":
            if value is None:
                self._print(f"ftype {ec.ftype}\n")
                return False
            ec.ftype = _strdic(value, _FTYPES) or ec.ftype
        else:
            self._print("Unrecognized or ambiguous command\a")
            return False
        return True

    def _show_text(self) -> str:
        """ec_show."""
        ec, ecf = self.ec, self.ec.ecf
        lines = ["harwood", f"image {self.image}", f"ftype {ec.ftype}",
                 f"labels {self.labels}", f"maxfeatures {ec.maxfeatures}",
                 f"match {_g(ec.match)}", f"zwidth {_g(self.zwidth)}",
                 f"fwidth {_g(ec.fwidth)}", f"database {self.database}",
                 f"coordlist {self.coordlist}", f"cradius {_g(ec.cradius)}",
                 f"threshold {_g(ec.threshold)}", f"minsep {_g(ec.minsep)}"]
        if ec.fitted:
            first = iraffmt.printf(float(ec.lines[0].fitdata[0]), "g", 8, double=True)
            lines += [f"function = {ecf.function}",
                      f"xorder = {ecf.xorder}, yorder = {ecf.yorder}",
                      f"niterate = {ecf.niterate}, lowreject = {iraffmt.g(ecf.low)}, "
                      f"highreject = {iraffmt.g(ecf.high)}",
                      f"Fit at first pixel = {first}"]
        return "\n".join(lines) + "\n"

    def _features_text(self) -> str:
        """ec_log."""
        if not self.features:
            return ""
        lines = ["", time.strftime("%a %H:%M:%S %d-%b-%Y"),
                 f"Features identified in image {self.image}.",
                 f"      {'Ap':>3} {'Line':>4} {'Order':>5} {'Pixel':>8} {'Fit':>10} "
                 f"{'User':>10} {'Residual':>10} {'Fwidth':>6} {'Reject':>6}"]
        good = []
        for i, f in enumerate(self.features, 1):
            resid = None if f.user is None else f.fit - f.user
            if resid is not None and f.used:
                good.append(resid)
            pix = iraffmt.printf(float(f.pix), "f", 2, width=8).rjust(8)
            width = iraffmt.printf(float(f32(f.fwidth)), "f", 2, width=6).rjust(6)
            order = "INDEF" if f.order is None else f.order
            lines.append(f"{i:5d} {f.ap:3d} {self.ec.index(f.ap) + 1:4d} {order:>5} {pix} "
                         f"{_d(f.fit)} {_d(f.user)} {_d(resid)} {width} "
                         f"{'no' if f.used else 'yes':>6}")
        if len(good) > 1:
            rms = math.sqrt(sum(r * r for r in good) / len(good))
            lines.append(f"RMS = {iraffmt.printf(rms, 'g', 8, double=True)}")
        return "\n".join(lines) + "\n"

    # -------------------------------------------------------------- the graph

    def graph(self) -> Graph:
        """ec_graph1 and ec_graph2."""
        ec, gt = self.ec, self.gt
        line = ec.lines[ec.line]
        x = np.asarray(line.fitdata, dtype=f32).astype(float)
        y = np.asarray(line.data, dtype=float)
        if self.gtype == ZOOM and ec.current > 0:
            gt.params = f"Order {ec.ap}"
            centre, half = float(f32(ec.features[ec.current - 1].fit)), self.zwidth / 2
            x0, x1 = centre - half, centre + half
            inside = y[(x >= x0) & (x <= x1)]
            low, high = (float(inside.min()), float(inside.max())) if inside.size else (0, 1)
            window = (x0, x1, low - 0.2 * (high - low), high + 0.2 * (high - low))
        else:
            order = "INDEF" if ec.order is None else ec.order
            gt.params = f"Aperture {ec.ap}, Image line {ec.line + 1}, Order {order}"
            low, high = float(y.min()), float(y.max())
            window = gt.swind((float(min(x[0], x[-1])), float(max(x[0], x[-1]))),
                              (low - 0.2 * (high - low), high + 0.2 * (high - low)))
        self._window = window
        ticks = []
        upward = ec.ftype == "emission"
        for i, f in enumerate(ec.features, 1):
            if f.ap != ec.ap or not min(window[:2]) <= f.fit <= max(window[:2]):
                continue
            pix = max(1, min(int(f.pix), y.size - 1))
            pair = float(y[pix - 1]), float(y[pix])
            ticks.append(Tick(float(f.fit), max(pair) if upward else min(pair), upward,
                              self._mark_label(i, f)))
        self.newgraph = False
        labels = (gt.label("x"), gt.label("y"))
        if gt.transpose:
            labels = labels[::-1]
        return Graph("\n".join(gt.title_block()), labels[0], window, *gt.on_screen(x, y),
                     ticks, labels[1], DRAWN.get(gt.type, "mark"), gt.mark,
                     (gt.xsize, gt.ysize), gt.logs())

    def _mark_label(self, number: int, feature) -> str:
        if self.labels == "index":
            return str(number)
        if self.labels == "pixel":
            return iraffmt.printf(float(feature.pix), "f", 2)
        if self.labels == "user" and feature.user is not None:
            return iraffmt.printf(float(feature.user), "f", 4)
        return ""
