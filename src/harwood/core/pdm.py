"""Phase dispersion minimization: the period of a light curve sampled as it could be.

At each trial period the data are folded, the phases cut into bins, and the variance
within the bins compared with that of all the data: theta. At the true period each bin
holds one part of the curve and theta is small. Five bins twice, offset by half a bin, for
fewer than a hundred points and ten for more, segment by segment. The significance is the
fraction of a hundred shuffles of the data that do no better at that period.

The arithmetic is IRAF's, in double and in its order. Four things of pdm are not repeated:

* the phases were taken from an epoch cut to a whole number, so that the point they are
  measured from was not at phase 0; here it is;
* m on a graph against frequency gave the frequency as the period, and kept it as such;
* , and . set the frequency limit of the wrong end, and the next graph against frequency
  looked for its minimum where there was nothing;
* :show wrote the largest period as 5.12.12 (a slip in the format).

From iraf-community 2.18: noao/astutil/pdm. See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import artdata, astfunc, gtools, icfit, iraffmt
from .evvexpr import CHAR, DOUBLE, INT, Op, scalar
from .gio import widened
from .graph import Graph
from .icfitbits import _xranges
from .icfitsession import VIEWPORT, IcfitSession

f32 = np.float32
EPS = float(np.finfo(np.float64).eps)
MAX_RANGES = 20
BIN10 = 100                     #: points in a segment for ten bins, not five twice
TRIES = 100
DATA, PERIOD, FREQUENCY, PHASE = "data", "period", "frequency", "phase"
COMMANDS = ("show", "vshow", "minp", "maxp", "minf", "maxf", "ntheta", "sample", "signif",
            "ampep", "phase", "unreject", "alldata", "origdata")

KEYS = [
    ("h", "the data against time"),
    ("k", "theta against period, worked out with the points and ranges there are"),
    ("i", "theta against frequency"),
    ("p", "the phase curve at the cursor's period or frequency (theta graphs)"),
    ("m", "the smallest theta between here and the next key's position; it is remembered"),
    (",", "the cursor's period or frequency is the least to search"),
    (".", "the cursor's period or frequency is the greatest to search"),
    ("g", "significance of the cursor's period, or of the phase curve's"),
    ("a", "amplitude, and the epoch: the time of the largest number"),
    ("d", "delete the point nearest the cursor (data and phase graphs)"),
    ("u", "undelete the point nearest the cursor"),
    ("s", "a range of times from here to the next key's position (data graph)"),
    ("t", "all the times again"),
    ("f", "fit the data, or the phase curve, with icfit"),
    ("j", "take the fit of f away and go on with the residuals"),
    ("x", "take a straight line away: a slow trend"),
    ("e", "error bars on the phase curve, on and off"),
    ("z", "turn the magnitudes over"),
    ("r", "draw again"),
    ("?", "IRAF's list of keys"),
    ("q", "done"),
    (":", "show, vshow, minp, maxp, minf, maxf, ntheta, sample, signif, ampep, phase, "
          "unreject, alldata, origdata"),
]


class PdmError(ValueError):
    """What cannot be worked out, in IRAF's words where it has them."""


def say(template: str, *values) -> str:
    ops = [Op(CHAR, v) if isinstance(v, str) else
           scalar(INT if isinstance(v, int) else DOUBLE, v) for v in values]
    return astfunc.formatted(template, ops)[0]


def read(names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Times, magnitudes and errors of the files, and what was said of lines left out:
    a line of one number is a magnitude, the times then 1, 2, 3."""
    xs, ys, es, notes = [], [], [], []
    columns = lineno = 0
    for name in names:
        for line in Path(name).read_text(encoding="utf-8", errors="replace").splitlines():
            lineno += 1
            if not line.strip():
                continue
            values = []
            for word in line.split()[:3]:
                value = iraffmt.ctod(word)
                if value is None:
                    break
                values.append(value)
            columns = columns or len(values)
            if len(values) < min(columns, 3) or not values:
                what = ("no args", "only one arg", "only two args")[len(values)]
                notes.append(f"{what}; {name}, line {lineno}: {line.strip()}")
                continue
            if len(values) == 1:
                values = [len(xs) + 1.0, values[0]]
            xs.append(values[0])
            ys.append(values[1])
            es.append(values[2] if len(values) > 2 else 0.0)
    return np.array(xs, float), np.array(ys, float), np.array(es, f32), notes


@artdata.jit
def _shuffle(n, state, order):
    """pdm_ranperm: a hash with urand, and the next free place where it is taken."""
    free = np.ones(n, dtype=np.int64)
    pos = 0
    for count in range(n):
        pos = (pos + int(artdata.urand(state) * np.float32(n)) + 1) % n
        while free[pos] == 0:
            pos = (pos + 1) % n
        order[count] = pos
        free[pos] = 0


@dataclass
class Frame:
    """A graph, as it is now: the points or the curve, and what is marked on it."""

    kind: str
    title: list[str]
    xlabel: str
    ylabel: str
    window: tuple[float, float, float, float]
    x: np.ndarray
    y: np.ndarray
    deleted: np.ndarray
    plus: bool = True
    errors: np.ndarray | None = None
    bars: list[tuple[float, float, float, float]] = field(default_factory=list)
    minimum: float | None = None

    def graph(self) -> Graph:
        g = Graph(self.title, self.xlabel, self.ylabel)
        g.window = self.window
        if self.kind in (PERIOD, FREQUENCY):
            g.line(self.x, self.y)
            if self.minimum is not None:
                g.line([self.minimum] * 2, self.window[2:], 3, 2)
            return g
        for k, (x, y) in enumerate(zip(self.x, self.y, strict=True)):
            if self.errors is not None:
                g.mark(x, y, "circle", 1.0, 1.0)
                g.mark(x, y, "vebar", 2.0, -2.0 * float(self.errors[k]))
            else:
                size = 2.0 if self.plus else 1.0
                g.mark(x, y, "plus" if self.plus else "point", size, size)
            if self.deleted[k]:
                g.mark(x, y, "cross", 2.0, 2.0, 2)
        for x1, y1, x2, y2 in self.bars:
            g.line([x1, x2], [y1, y2])
        return g


class Session:
    """The data, what is known of its period, and pdm's keys."""

    def __init__(self, x, y, errors, name: str, minp: float = 0.0, maxp: float = 0.0,
                 ntheta: int = 200, pluspoint: int = 50, flip: bool = False) -> None:
        self.x = np.asarray(x, float)
        self.original = np.asarray(y, float).copy()
        self.y = self.original.copy()
        self.errors = np.asarray(errors, f32)
        self.inuse = np.ones(self.x.size, dtype=np.int64)
        self.name, self.ntheta, self.pluspoint, self.flip = name, ntheta, pluspoint, flip
        self.pmin = self.pmax = self.fmin = self.fmax = 0.0
        self._period("min", float(f32(minp)))
        self._period("max", float(f32(maxp)))
        self.sample = "*"
        self.residuals = self.errorbars = False
        self.minr = self.amplitude = self.epoch = 0.0
        self.period = 0.0               #: the phase curve's
        self.xth = self.yth = np.zeros(0)
        self.xph = self.yph = np.zeros(0)
        self.order = np.zeros(0, dtype=np.int64)
        self.variance = 0.0
        self.specs = {DATA: icfit.FitSpec(), PHASE: icfit.FitSpec()}
        self.curve = None               #: the data's fit, which j takes away
        self.kind = DATA
        self.state = ""                 #: "s" or "m", waiting for the other end
        self.sub: IcfitSession | None = None
        self.done = False
        self.out = ""

    # ------------------------------------------------------------ the numbers

    def _period(self, end: str, value: float) -> None:
        """A limit of the search as a period: the other end's as a frequency."""
        setattr(self, f"p{end}", value)
        if value > EPS:
            setattr(self, "fmax" if end == "min" else "fmin", 1.0 / value)

    def _frequency(self, end: str, value: float) -> None:
        setattr(self, f"f{end}", value)
        if value > EPS:
            setattr(self, "pmax" if end == "min" else "pmin", 1.0 / value)

    def default_limits(self) -> None:
        """pdm_minmaxp: twice the least separation, and four times all the time."""
        if self.x.size < 2:
            raise PdmError("two points at least are needed")
        whole = float(self.x[-1] - self.x[0])
        self._period("min", 2.0 * min(whole, float(np.diff(self.x).min())))
        self._period("max", 4.0 * whole)

    def autorange(self, nsigma: float) -> int:
        """pdm_autorang: a new range wherever the gap is nsigma over the mean."""
        n = self.x.size
        if n < 2:
            return 0
        gaps = [float(v) for v in np.diff(self.x)]
        total = square = 0.0
        for gap in gaps:
            square += gap ** 2
            total += gap
        sd = max((square - total ** 2 / n) / (n - 1), 0.0) ** 0.5
        limit = float(self.x[-1] - self.x[0]) / (n - 1) + sd * float(f32(nsigma))
        sample, start, count = "", 0, 0
        for i, gap in enumerate(gaps):
            if gap > limit:
                count += 1
                if count > MAX_RANGES:
                    raise PdmError("Max num ranges exceeded in autorange")
                begin, end = float(self.x[start]), float(self.x[i])
                if i + 2 < n:
                    start = i + 1
                sample += say(" %g:%g", begin, end)
        if start:
            sample += say(" %g:%g", float(self.x[start]), float(self.x[-1]))
        self.sample = sample if count else "*"
        return count

    def _statistics(self) -> None:
        square = total = 0.0
        used = self.y[self.inuse == 1].tolist()
        for value in used:
            square += value ** 2
            total += value
        if len(used) < 2:
            raise PdmError("fewer than two points are left: undelete some")
        self.variance = (square - total ** 2 / len(used)) / (len(used) - 1)
        if not self.variance > 0:
            raise PdmError("the magnitudes are all the same")

    def _segments(self) -> list[list[int]]:
        said: list[str] = []
        ranges = _xranges(self.sample, self.x, said, merge=False)
        if not ranges:
            raise PdmError(f"no data in the ranges of the sample,{self.sample}")
        return ranges

    def theta(self, segments, period: float, y=None, inuse=None) -> float:
        """pdm_theta; with y and inuse, pdm_thetaran, whose phases start at the first
        point instead of at each segment's."""
        shuffled = y is not None
        y = self.y if y is None else y
        inuse = self.inuse if inuse is None else inuse
        s2, ndof = 0.0, 0
        for first, last in segments:
            x = self.x[first:last + 1]
            zero = self.x[0] if shuffled else x.min()
            kept = inuse[first:last + 1] != 0
            values = y[first:last + 1][kept]
            p = (x[kept] - zero) / period
            phase = p - np.trunc(p)
            if last - first >= BIN10:
                groups = [(np.trunc(10.0 * phase + 0.5).astype(np.int64) % 10, range(10))]
            else:
                even = 2 * (np.trunc(5.0 * phase + 0.5).astype(np.int64) % 5)
                odd = 2 * np.trunc(5.0 * phase).astype(np.int64) + 1
                groups = [(np.concatenate([even, odd]), range(10))]
                values = np.concatenate([values, values])
            for where, bins in groups:
                number = np.bincount(where, minlength=10)
                sums = np.bincount(where, weights=values, minlength=10)
                squares = np.bincount(where, weights=values ** 2, minlength=10)
                for j in bins:
                    if number[j] > 1:
                        k = int(number[j])
                        ndof += k - 1
                        s2 += float(squares[j]) - float(sums[j]) ** 2 / k
        return (s2 / ndof) / self.variance if ndof else math.nan

    def all_theta(self, kind: str) -> None:
        """pdm_alltheta: at ntheta periods, each a constant factor over the last."""
        if self.pmin < EPS and self.pmax < EPS:
            self.default_limits()
        if self.pmax <= self.pmin:
            raise PdmError("maxp smaller or equal minp in alltheta")
        if self.ntheta < 1:
            raise PdmError("alltheta: num thpts < 1")
        n = self.x.size
        mean = 0.0
        for value in self.y.tolist():
            mean += value
        mean /= n
        y = self.y - mean
        low = float(y.min())
        scale = float(y.max()) - low
        if not scale > 0:
            raise PdmError("the magnitudes are all the same")
        kept, self.y = self.y, (y - low) / scale
        try:
            self._statistics()
            if self.pmin <= EPS:
                self._period("min", self.pmax / self.ntheta)
            factor = 1.0 if self.ntheta == 1 else \
                math.pow(self.pmax / self.pmin, float(f32(1.0) / f32(self.ntheta - 1)))
            segments = self._segments()
            xth, yth, period = [], [], self.pmin
            for _ in range(self.ntheta):
                yth.append(self.theta(segments, period))
                xth.append(period if kind == PERIOD else 1.0 / period)
                period *= factor
            if not np.isfinite(yth).any():
                raise PdmError("no bin holds two points: there are too few for any period")
        except PdmError:
            self.y = kept
            raise
        # and back, which leaves IRAF's rounding in the data
        self.y = (self.y * scale + low) + mean
        self.xth, self.yth, self.kind = np.array(xth), np.array(yth), kind
        self._remember()

    def least(self, start: float, end: float) -> int:
        """pdm_findmin: the smallest theta strictly between two places, or the first."""
        inside = (self.xth > start) & (self.xth < end) & np.isfinite(self.yth)
        if not inside.any():
            return 0
        return int(np.argmin(np.where(inside, self.yth, np.inf)))

    def _remember(self) -> None:
        ends = (self.pmin, self.pmax) if self.kind == PERIOD else (self.fmin, self.fmax)
        value = float(self.xth[self.least(*ends)])
        self.minr = value if self.kind == PERIOD else 1.0 / value

    def significance(self, period: float) -> float:
        self._statistics()
        segments = self._segments()
        own = self.theta(segments, period)
        state, _ = artdata.new_state(1)
        order = np.zeros(self.x.size, dtype=np.int64)
        fewer = 0
        for _ in range(TRIES):
            _shuffle(self.x.size, state, order)
            if self.theta(segments, period, self.y[order], self.inuse[order]) < own:
                fewer += 1
        return 1.0 - fewer / TRIES

    def ampep(self) -> None:
        used = np.flatnonzero(self.inuse)
        if not used.size:
            raise PdmError("no points are left: undelete some")
        values = self.y[used]
        top = int(np.argmax(values))
        self.amplitude = float(values[top] - values.min())
        self.epoch = float(self.x[used[top]])

    def phase(self, period: float) -> None:
        """The curve folded, from the epoch, in the order of its phases; twice."""
        if not period > EPS:
            raise PdmError("the period must be more than 0")
        self.ampep()
        p = (self.x - self.epoch) / period
        phases = p - np.floor(p)
        phases[phases >= 1.0] = 0.0
        order = np.array(artdata.qsort(list(range(self.x.size)), phases),
                         dtype=np.int64)
        self.order, self.period, self.kind = order, period, PHASE
        self.xph = np.concatenate([phases[order], phases[order] + 1.0])
        self.yph = np.concatenate([self.y[order], self.y[order]])

    # ------------------------------------------------------------- the report

    def show(self, verbose: bool = False) -> str:
        out = say("minimum period searched = %12.12g, maximum = %12.12g\n", self.pmin,
                  self.pmax)
        out += say("period = %12.12g, amplitude = %12.12g, epoch = %12.12g\n", self.minr,
                   self.amplitude, self.epoch)
        if verbose:
            row = "index = %d, x = %12.12g, y = %12.12g\n"
            out += "The working data vector is as follows: \n"
            for i, (x, y) in enumerate(zip(self.x, self.y, strict=True), 1):
                out += say(row, i, float(x), float(y))
            if self.xph.size:
                out += "\nThe phase curve vector is as follows: \n"
                for i in range(self.x.size):
                    out += say(row, i + 1, float(self.xph[i]), float(self.yph[i]))
        return out

    # --------------------------------------------------------------- the graph

    def _window(self, x, y, flip: bool) -> tuple[float, float, float, float]:
        out = []
        for values in (x, y):
            values = np.asarray(values, f32)
            values = values[np.isfinite(values)]
            low, high = f32(values.min()), f32(values.max())
            room = f32(f32(high - low) * f32(0.05))
            out += widened(float(f32(low - room)), float(f32(high + room)))
        return (out[0], out[1], out[3], out[2]) if flip else tuple(out)

    def frame(self) -> Frame:
        n = self.x.size
        plus = n <= self.pluspoint
        if self.kind == DATA:
            window = self._window(self.x, self.y, self.flip)
            what = "Data with fit removed" if self.residuals else "Data"
            return Frame(DATA, [f"File = {self.name}", what, f"numpts = {n}"], "obs time",
                         "magnitude", window, self.x, self.y, self.inuse == 0, plus,
                         bars=self._bars(window))
        if self.kind == PHASE:
            title = [say("Phase curve at period %12.12g, frequency %12.12g", self.period,
                         1.0 / self.period), f"File = {self.name}, numpts = {n}"]
            errors = None
            if self.errorbars and self.errors[self.order][0] > np.finfo(f32).eps:
                errors = np.tile(self.errors[self.order], 2)
            return Frame(PHASE, title, "phase", "magnitude",
                         self._window(self.xph, self.yph, self.flip), self.xph, self.yph,
                         np.tile(self.inuse[self.order] == 0, 2), plus, errors)
        minimum = self.minr if self.kind == PERIOD else 1.0 / self.minr
        title = [say("File = %s, minimum = %12.12g", self.name, minimum),
                 f"Theta vs {self.kind.capitalize()}", f"numpts = {self.xth.size}"]
        return Frame(self.kind, title, self.kind, "theta",
                     self._window(self.xth, self.yth, False), self.xth, self.yth,
                     np.zeros(self.xth.size, bool), minimum=minimum)

    def _bars(self, window) -> list[tuple[float, float, float, float]]:
        """rg_gxmark: each range between two ticks, at the foot of the graph."""
        if "*" in self.sample:
            return []
        left, right, low, high = window
        dy = high - low
        y1, y2 = low + dy / 100, low + dy / 100 + dy / 20
        bars = []
        for first, last in _xranges(self.sample, self.x, [], merge=False):
            a, b = float(self.x[first]), float(self.x[last])
            bars += [(at, y1, at, y2) for at in (a, b) if left < at < right]
            bars.append((a, (y1 + y2) / 2, b, (y1 + y2) / 2))
        return bars

    # ---------------------------------------------------------------- the keys

    def _print(self, text: str) -> None:
        self.out += text

    def _wrong(self, key: str) -> None:
        self._print(f"Wrong type of plot for {key} key \a\n")

    def _at(self, x: float) -> float:
        """The cursor's period, whichever axis it is on."""
        period = x if self.kind == PERIOD or not x else 1.0 / x
        if not period > EPS:
            raise PdmError("the cursor is not at a period greater than 0")
        return period

    def key(self, key: str, x: float = 0.0, y: float = 0.0, scale=None,
            rest: str = "") -> None:
        """One key at the cursor. What cannot be done is said, and nothing changes."""
        x, y = float(f32(x)), float(f32(y))
        try:
            self._key(key, x, y, scale, rest)
        except PdmError as error:
            self.state = ""
            self._print(f"{error}\a\n")

    def _key(self, key: str, x: float, y: float, scale, rest: str) -> None:
        if self.state:
            self._second(x)
            return
        theta = self.kind in (PERIOD, FREQUENCY)
        if key == "q":
            self.done = True
        elif key == "?":
            self._print(gtools.pagefile("pdm.key"))
        elif key == ":":
            self._colon(rest)
        elif key == "h":
            self.kind = DATA
        elif key == "f":
            self._fit()
        elif key in "ik":
            self.all_theta(FREQUENCY if key == "i" else PERIOD)
        elif key == "p":
            if theta:
                self.phase(self._at(x))
            else:
                self._print("Wrong type of plot on screen for p key\a\n")
        elif key in "du":
            self._mark(x, y, scale, key == "d")
        elif key == "j":
            self._subtract()
        elif key == "s":
            if self.kind == DATA:
                if "*" in self.sample:
                    self.sample = ""
                self.state, self._first = "s", x
                self._print("again:\n")
            else:
                self._wrong("s")
        elif key == "t":
            self.sample = "*"
        elif key == "g":
            if theta:
                self._print(say("Significance at cursor = %g\n",
                                self.significance(self._at(x))))
            elif self.kind == PHASE:
                self._print(say("Significance of this period = %g\n",
                                self.significance(self.period)))
            else:
                self._wrong("g")
        elif key == "a":
            if self.kind == DATA:
                self._wrong("a")
            else:
                self.ampep()
                self._print(say("amplitude of data = %g, epoch = %g\n", self.amplitude,
                                self.epoch))
        elif key in ",.":
            self._limit(key, x)
        elif key == "m":
            if theta:
                self.state, self._first = "m", x
                self._print("again:\n")
            else:
                self._print("Wrong type of plot for m key. \a\n")
        elif key == "r":
            if theta:
                self._remember()
        elif key == "e":
            self.errorbars = not self.errorbars
        elif key == "x":
            self._trend()
        elif key == "z":
            self.flip = not self.flip
        else:
            self._print("\a\n? for help or (h,f,i,k,p,d,u,j,s,t,g,a,m,r,x,q,:)\n")

    def _second(self, x: float) -> None:
        state, self.state = self.state, ""
        first = self._first
        if state == "s":
            self.sample += say(" %g:%g", first, x)
            self._print(" \n")
            return
        value = float(self.xth[self.least(min(first, x), max(first, x))])
        self.minr = value if self.kind == PERIOD else 1.0 / value
        self._print(say("period at minimum = %g, frequency = %g\n", self.minr,
                        1.0 / self.minr))

    def _limit(self, key: str, x: float) -> None:
        end = "min" if key == "," else "max"
        if self.kind == PERIOD:
            self._period(end, x)
        elif self.kind == FREQUENCY:
            self._frequency(end, x)
        else:
            self._wrong(key)
            return
        self._print(say(f"{end}{self.kind[0]} now %g\n", x))

    def _mark(self, x: float, y: float, scale, delete: bool) -> None:
        if self.kind not in (DATA, PHASE):
            return
        frame, n = self.frame(), self.x.size
        gone = frame.deleted[:n]
        found = gtools.GTools().nearest(np.asarray(frame.x[:n], f32),
                                        np.asarray(frame.y[:n], f32), x, y, frame.window,
                                        VIEWPORT, scale, ~gone if delete else gone)
        if found is not None:
            self.inuse[found if self.kind == DATA else self.order[found]] = int(not delete)

    # ----------------------------------------------------------------- the fits

    def _fit(self) -> None:
        if self.kind in (PERIOD, FREQUENCY):
            self._print("Can't fit a THETA plot \a\n")
            return
        n = self.x.size
        if n < 2:
            return
        if self.kind == DATA:
            x, y, w, label = self.x, self.y, self.inuse, "obs time"
        else:
            x, y, w = self.xph[:n], self.yph[:n], self.inuse[self.order]
            label = "phase"
        ends = (float(f32(x.min())), float(f32(x.max())))
        self.sub = IcfitSession(x, y, self.specs[self.kind], w.astype(float), self.name,
                                label, "magnitude", "mark", ends)
        self.sub.real = False

    def fit_finished(self) -> None:
        """What pdm does when icfit's q comes back."""
        sub, self.sub = self.sub, None
        self._print(sub.take())
        used = (sub.wts != 0).astype(np.int64)
        self.specs[self.kind] = replace(sub.spec)
        n = self.x.size
        if used.size != n:
            self._print("The points added in the fit are not kept\a\n")
            return
        if self.kind == PHASE:
            self.inuse[self.order] = used
            return
        self.x, self.y, self.inuse = sub.x.copy(), sub.y.copy(), used
        self.curve = sub.result()

    def _subtract(self) -> None:
        if self.curve is None:
            self._print("Fit has not been done. \a\n")
        elif self.residuals:
            self._print("Already using residuals. \a\n")
        else:
            self.y = self.y - np.asarray(self.curve(self.x), float)
            self.residuals = True

    def _trend(self) -> None:
        """x: a straight line, fitted to the points in use."""
        if int(self.inuse.sum()) < 2:
            raise PdmError("two points at least are needed for the line")
        line = icfit.fit(self.x, self.y, icfit.FitSpec(function="spline1", order=1,
                                                       niterate=0),
                         weights=self.inuse.astype(float),
                         xrange=(float(self.x.min()), float(self.x.max())))
        self.curve = line
        if self.residuals:
            self._print("Already using residuals. \a\n")
            return
        self._subtract()
        self.curve, self.kind = None, DATA

    # ------------------------------------------------------------ colon commands

    def _colon(self, text: str) -> None:
        words = text.split()
        if words and words[0] == ":":
            words = words[1:]
        found = gtools.strdic(words[0], COMMANDS) if words else 0
        if not found:
            self._print("\av/show minp/f maxp/f ntheta sample signif ampep phase unreject "
                        "all/origdata\n")
            return
        command = COMMANDS[found - 1]
        value = iraffmt.ctod(words[1]) if len(words) > 1 else None
        if command in ("show", "vshow"):
            report = self.show(command == "vshow")
            if len(words) > 1:
                try:
                    with open(words[1], "a", encoding="utf-8", newline="\n") as file:
                        file.write(report)
                except OSError as error:
                    self._print(f"Cannot open file ({words[1]}): {error.strerror}\a\n")
            else:
                self._print(report)
        elif command in ("minp", "maxp", "minf", "maxf"):
            end, period = command[:3], command[3] == "p"
            if value is not None:
                (self._period if period else self._frequency)(end, value)
            else:
                self._print(say(f"Current {end}imum {'period' if period else 'frequency'} "
                                "= %g\n", float(getattr(self, command[3] + end))))
        elif command == "ntheta":
            if value is not None:
                self.ntheta = int(value)
                if self.ntheta > 500:
                    self._print("Large ntheta => long calculation time \a\n")
            else:
                self._print(say("Number of theta points = %g\n", self.ntheta))
        elif command == "sample":
            if len(words) > 1:
                self.sample = " " + " ".join(words[1:])
            else:
                self._print(f"sample = {self.sample}\n")
        elif command in ("signif", "ampep", "phase"):
            self._at_period(command, value)
        elif command == "alldata":
            self.sample = "*"
        else:
            if command == "unreject":
                self.inuse[:] = 1
            else:
                self.kind = DATA
            self.y, self.residuals = self.original.copy(), False
            if command == "unreject" and self.kind == PHASE:
                self.phase(self.period)

    def _at_period(self, command: str, value: float | None) -> None:
        period = value if value is not None else self.minr
        if period < EPS:
            self._print("No remembered minimum period. \a\n")
        elif command == "signif":
            self._print(say("Significance at period %g = %g\n", period,
                            self.significance(period)))
        elif command == "ampep":
            self.ampep()
            self._print(say("amplitude of data at period %g = %g, epoch = %g\n", period,
                            self.amplitude, self.epoch))
        else:
            self.phase(period)

    # -------------------------------------------------------------- a whole run

    def run_commands(self, reads) -> None:
        """A cursor file's reads, (x, y, wcs, key, the rest of the line)."""
        for x, y, _, key, rest in reads:
            if self.sub is not None:
                if self.sub.state in ("fit", "second"):
                    self.sub.key(key, x, y, rest=rest)
                while self.sub.state not in ("fit", "second"):
                    self.sub.answer(None)
                if self.sub.done:
                    self.fit_finished()
                continue
            self.key(key, x, y, rest=rest)
            if self.done:
                return
        if self.sub is not None:
            self.fit_finished()
