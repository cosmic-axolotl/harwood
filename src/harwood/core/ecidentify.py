"""Echelle dispersion solutions: one function of the pixel and the order for every order.

From noao/onedspec/ecidentify and its ecffit. In an echelle the orders overlap in what
they obey: order number times wavelength is nearly the same smooth function of the pixel
in all of them. So the lines of all the orders are fitted together,

    order = offset +/- aperture          wavelength = f(pixel, order) / order

with f a two dimensional chebyshev or legendre, and an order with two lines, or none,
borrows its solution from its neighbours. Which order an aperture is nobody has to know:
the offset is moved until the residuals are smallest, since only the right one makes the
products line up.

Kept as IRAF has them, because they decide what is written:

* the line list gives a match only if the next line below is 1.25 times farther; the
  line above is not looked at;
* a feature's first guess, when the line list or a shift places it, is bisected with the
  function of the aperture on the screen whatever the feature's own: a guess up to half a
  pixel out, from which the centring starts.

Where IRAF is wrong and harwood is not: see the session's `y` key (core.ecsession), and
`fitpt`, which without a solution takes the wavelengths of the feature's own order and not
those of the order on the screen.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import gsurfit
from .center1d import center1d
from .identify import DXMIN, MAX_REAL, LineList, find_peaks, nint

f32 = np.float32
FUNCTIONS = ("chebyshev", "legendre")
NBIN = 10                       #: the differences ec_shift's mode is taken over


class EcfitError(ValueError):
    """ecf_solve's: No degrees of freedom."""


@dataclass
class OrderFit:
    """ecffit's common block, and its surface."""

    function: str = "chebyshev"
    xorder: int = 2
    yorder: int = 2
    niterate: int = 0
    low: float = 3.0
    high: float = 3.0
    #: 0 until a fit or a record says which way the orders run
    slope: int = 0
    offset: int = 0
    shift: float = 0.0
    xmin: float = 1.0
    xmax: float = 2.0
    ymin: float = 1.0
    ymax: float = 2.0
    rms: float = 0.0
    nreject: int = 0
    surface: gsurfit.Surface | None = None
    said: str = ""              #: "Singular solution\n", for the terminal

    # ---------------------------------------------------------- evaluating

    def order(self, aperture: int) -> int:
        """ecf_oeval."""
        return self.slope * aperture + self.offset

    def eval(self, aperture: int, x: float) -> float:
        """ecf_eval, with a surface."""
        y = float(self.order(aperture))
        return (float(gsurfit.evaluate(self.surface, x, y)) + self.shift) / y

    def vector(self, aperture: int, x: np.ndarray) -> np.ndarray:
        """ecf_vector."""
        y = float(self.order(aperture))
        out = gsurfit.vector(self.surface, x, np.full(len(x), y)) / y
        return out + self.shift / y if self.shift != 0 else out

    # ------------------------------------------------------------- fitting

    def _products(self, x, y, z, w, offset: int):
        """order * wavelength fitted with this offset, the orders of the surface dropped
        while they are too many for the points: the surface and the residuals."""
        if self.slope == 1:
            ya, yb = offset + self.ymin, offset + self.ymax
        else:
            ya, yb = offset - self.ymax, offset - self.ymin
        order = y * float(self.slope) + float(offset)
        while True:
            surface = gsurfit.init(self.function, self.xorder, self.yorder, gsurfit.XFULL,
                                   self.xmin, self.xmax, ya, yb)
            status = gsurfit.fit(surface, x, order, order * z, w)
            if status == gsurfit.OK:
                break
            if self.xorder > 2 or self.yorder > 2:
                self.xorder, self.yorder = max(2, self.xorder - 1), max(2, self.yorder - 1)
                continue
            if status == gsurfit.NO_DEG_FREEDOM:
                raise EcfitError("No degrees of freedom")
            self.said += "Singular solution\n"
            break
        return surface, z - gsurfit.vector(surface, x, order) / order

    def solve(self, x, y, z, w, fixed: bool) -> np.ndarray:
        """ecf_solve: the residuals. Unless `fixed`, which way the orders run is read from
        the shortest and the longest wavelengths, and the offset goes up, or down, while
        that lowers the rms by a thousandth."""
        if not fixed:
            self.slope = 1 if y[int(np.argmin(z))] >= y[int(np.argmax(z))] else -1
        self.shift = 0.0
        least = int(1.0 - self.ymin) if self.slope == 1 else int(1.0 + self.ymax)
        self.offset = max(self.offset, least)
        if fixed:
            self.surface, r = self._products(x, y, z, w, self.offset)
            self.rms = rms(r, w)
            return r
        best, self.surface, self.rms = None, None, math.inf
        offset, step, tried = self.offset, 1, 0
        while (offset + self.ymin if self.slope == 1 else offset - self.ymax) >= 1.0:
            surface, r = self._products(x, y, z, w, offset)
            tried += 1
            new = rms(r, w)
            if best is None or new < 0.999 * self.rms:
                self.surface, self.offset, self.rms, best = surface, offset, new, r
            else:
                if tried > 2:
                    break
                offset, step = self.offset, -step
            offset += step
        return best

    def fit(self, x, y, z, w, fixed: bool) -> tuple[np.ndarray, np.ndarray]:
        """ecf_solve and ecf_reject: the residuals, and the weights with 0 for the points
        rejected as well as for those deleted."""
        x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
        w = np.array(w, dtype=float)
        try:
            r = self.solve(x, y, z, w, fixed)
            self.nreject = 0
            if self.niterate == 0 or (self.low == 0 and self.high == 0):
                return r, w
            for _ in range(self.niterate):
                low = -self.low * self.rms if self.low > 0 else -MAX_REAL
                high = self.high * self.rms if self.high > 0 else MAX_REAL
                out = (w != 0) & ((r > high) | (r < low))
                if not out.any():
                    break
                w[out] = 0.0
                r = self.solve(x, y, z, w, fixed)
                self.nreject += int(out.sum())
        except (EcfitError, gsurfit.GsurfitError):
            self.surface = None
            raise
        return r, w


def rms(r, w) -> float:
    """ecf_rms."""
    kept = np.asarray(r)[np.asarray(w) != 0]
    return math.sqrt(float(np.sum(kept * kept)) / kept.size) if kept.size else math.nan


@dataclass
class EcFeature:
    ap: int
    order: int | None
    pix: float
    fit: float
    user: float | None
    fwidth: float = 4.0
    ftype: str = "emission"
    used: bool = True               #: False: rejected by the fit, and kept


def _trusted(feature: EcFeature) -> bool:
    """Whether a line counts for a shift: not when the fit rejected it, as in identify. IRAF's
    echelle version counts those too, and how wrong they were goes in as if the spectrograph
    had moved."""
    return feature.used


@dataclass
class Line:
    """One order of the spectrum: its aperture, what order it is, its pixels."""

    ap: int
    order: int | None
    data: np.ndarray
    own: object = None              #: the wavelengths it came with, dispcor's, or None
    fitdata: np.ndarray = field(default=None)  # type: ignore[assignment]


@dataclass
class Echelle:
    """The ec structure: the orders of a spectrum, the features of all of them, the fit."""

    lines: list[Line]
    ecf: OrderFit = field(default_factory=OrderFit)
    linelist: LineList | None = None
    maxfeatures: int = 100
    minsep: float = 2.0
    match: float = 1.0
    ftype: str = "emission"
    fwidth: float = 4.0
    cradius: float = 5.0
    threshold: float = 10.0
    units: str = ""
    features: list[EcFeature] = field(default_factory=list)
    line: int = 0                   #: EC_LINE, the order on the screen, from 0
    current: int = 0                #: EC_CURRENT, from 1; 0 with none
    newfeatures: bool = False
    newecf: bool = False

    # ------------------------------------------------------------- the orders

    def set_lines(self, lines: list[Line]) -> None:
        """ec_gdata: another image's orders; the features and the fit in hand stay."""
        self.lines, self.line = lines, 0

    @property
    def npts(self) -> int:
        return self.lines[self.line].data.size

    @property
    def ap(self) -> int:
        return self.lines[self.line].ap

    @property
    def order(self) -> int | None:
        return self.lines[self.line].order

    @property
    def fitted(self) -> bool:
        return self.ecf.surface is not None

    def rival(self) -> tuple[int, float, float, int] | None:
        """The other offset that fits these lines best, its rms and the one kept's, and the
        offset the smallest surface chooses: the more a surface bends, the better it takes
        up orders numbered wrong. None without lines enough to tell."""
        used = [f for f in self.features if f.user is not None and f.used]
        if len(used) <= self.ecf.xorder * self.ecf.yorder + 1:
            return None
        x, y, z = (np.array(v, dtype=float) for v in zip(
            *((f.pix, f.ap, f.user - self.ecf.shift / f.order) for f in used), strict=True))
        w = np.ones(len(used))

        def fit(offset, terms=99):
            trial = replace(self.ecf, xorder=min(terms, self.ecf.xorder),
                            yorder=min(terms, self.ecf.yorder), surface=None)
            return rms(trial._products(x, y, z, w, offset)[1], w)

        def near(offset):
            low = offset + min(self.ecf.slope * y)
            return [offset + d for d in range(-3, 4) if d and low + d >= 1]

        try:
            here = fit(self.ecf.offset)
            value, other = min((fit(o), o) for o in near(self.ecf.offset))
            simple = min([self.ecf.offset, *near(self.ecf.offset)], key=lambda o: fit(o, 3))
        except (EcfitError, ValueError):
            return None
        return other, value, here, simple

    def index(self, ap: int) -> int | None:
        """ec_line: which line an aperture is."""
        return next((i for i, line in enumerate(self.lines) if line.ap == ap), None)

    def limit(self) -> None:
        """What ec_dbread drops: features of an aperture this image has not, or off it."""
        kept = []
        for feature in self.features:
            index = self.index(feature.ap)
            if index is not None and 0.5 <= feature.pix <= self.lines[index].data.size + 0.5:
                kept.append(feature)
        self.features = kept

    # --------------------------------------------------------- the coordinates

    def fitpt(self, ap: int, pix: float) -> float:
        """ec_fitpt; without a fit the wavelengths the order came with, or the pixel."""
        if self.fitted:
            return self.ecf.eval(ap, pix)
        own = self.lines[self.index(ap)].own
        return pix if own is None else own.eval(pix)

    def update(self) -> None:
        """ec_fitdata: the coordinates of every pixel, and the orders the fit found."""
        for line in self.lines:
            pixels = np.arange(1.0, line.data.size + 1.0)
            if self.fitted:
                line.order = self.ecf.order(line.ap)
                line.fitdata = self.ecf.vector(line.ap, pixels)
            else:
                line.fitdata = pixels if line.own is None else \
                    np.asarray(line.own(pixels), dtype=f32).astype(float)

    def fit_features(self) -> None:
        """ec_fitfeatures."""
        for feature in self.features:
            feature.order = self.lines[self.index(feature.ap)].order
            feature.fit = self.fitpt(feature.ap, feature.pix)

    def fit_to_pix(self, coord: float, index: int | None = None) -> float | None:
        """ec_fittopix, on a line's pixels but, as IRAF, with the function of the aperture
        on the screen; without a fit it is the line's own wavelengths."""
        line = self.lines[self.line if index is None else index]
        fd, ap = line.fitdata, self.ap if self.fitted else line.ap
        rising = fd[0] < fd[-1]
        low, high = (fd[0], fd[-1]) if rising else (fd[-1], fd[0])
        if not low <= coord <= high:
            return None
        past = fd >= coord if rising else fd <= coord
        i = int(np.argmax(past))
        if fd[i] == coord:
            return float(i + 1)
        pix, dx = i + 0.5, 1.0
        while dx > DXMIN:
            dx /= 2
            below = self.fitpt(ap, pix) < coord
            pix += dx if below == rising else -dx
        return pix

    # ------------------------------------------------------------ the features

    def center(self, pix: float | None, index: int | None = None, width=None,
               ftype: str | None = None) -> float | None:
        """ec_center."""
        if pix is None:
            return None
        data = self.lines[self.line if index is None else index].data
        found = center1d(pix, data, self.fwidth if width is None else width,
                         ftype or self.ftype, self.cradius, self.threshold)
        return None if found is None else float(found)

    def peak(self, pix: float, index: int) -> float:
        """ec_peak: over the mean of the pixels fwidth to either side."""
        data = self.lines[index].data
        low = max(1, nint(pix - self.fwidth))
        high = min(data.size, nint(pix + self.fwidth))
        return float(f32(data[nint(pix) - 1] - f32((data[low - 1] + data[high - 1]) / f32(2))))

    def next(self, start: int) -> int | None:
        """ec_next: the next feature of the aperture on the screen."""
        return next((i for i in range(start + 1, len(self.features) + 1)
                     if self.features[i - 1].ap == self.ap), None)

    def previous(self, start: int) -> int | None:
        return next((i for i in range(start - 1, 0, -1)
                     if self.features[i - 1].ap == self.ap), None)

    def first(self) -> None:
        """No feature in hand, and then this aperture's first."""
        self.current = self.next(0) or 0

    def nearest(self, coord: float) -> None:
        """ec_nearest, among this aperture's."""
        self.current, best = 0, MAX_REAL
        for i, feature in enumerate(self.features, 1):
            if feature.ap == self.ap and abs(feature.fit - coord) < best:
                self.current, best = i, abs(feature.fit - coord)

    def newfeature(self, ap: int, pix, fit: float, user, fwidth=None, ftype=None) -> None:
        """ec_newfeature: in order of aperture and pixel, or in the place of one within
        minsep whose residual is larger."""
        if pix is None:
            return
        near, best = None, MAX_REAL
        for i, feature in enumerate(self.features):
            if feature.ap == ap and abs(pix - feature.pix) < best:
                near, best = i, abs(pix - feature.pix)
        new = EcFeature(ap, self.lines[self.index(ap)].order, pix, fit, user,
                        self.fwidth if fwidth is None else fwidth, ftype or self.ftype)
        if best >= self.minsep:
            near = len(self.features)
            while near > 0 and (ap, pix) < (self.features[near - 1].ap,
                                            self.features[near - 1].pix):
                near -= 1
            self.features.insert(near, new)
            self.newfeatures = True
        else:
            old = self.features[near]
            if user is not None and (old.user is None
                                     or abs(fit - user) < abs(old.fit - old.user)):
                self.features[near] = new
                self.newfeatures = True
        self.current = near + 1

    def match_line(self, value: float, out: float | None) -> float | None:
        """ec_match: the list's line nearest `value`, or `out` when none is near enough or
        the one before it is nearly as near. Without a list, the value."""
        if self.linelist is None or not len(self.linelist):
            return value
        delta = np.abs(value - self.linelist.values)
        i = int(np.argmin(delta))
        if delta[i] > f32(self.match) or (i > 0 and delta[i - 1] < 1.25 * delta[i]):
            return out
        return float(self.linelist.values[i])

    def locate(self) -> None:
        """ec_linelist: the list's lines in every order, the maxfeatures strongest."""
        if self.linelist is None or not len(self.linelist):
            return
        found: list[tuple] = []
        weakest, least = 0, MAX_REAL
        for index, line in enumerate(self.lines):
            low, high = sorted((line.fitdata[0], line.fitdata[-1]))
            for user in self.linelist.values:
                if user < low:
                    continue
                if user > high:
                    break
                pix = self.center(self.fit_to_pix(float(user), index), index)
                if pix is None:
                    continue
                fit = self.fitpt(line.ap, pix)
                if abs(fit - user) > f32(self.match):
                    continue
                peak = abs(self.peak(pix, index))
                if len(found) < self.maxfeatures:
                    found.append((line.ap, pix, fit, float(user), peak))
                    if peak < least:
                        weakest, least = len(found) - 1, peak
                elif peak > least:
                    found[weakest] = (line.ap, pix, fit, float(user), peak)
                    weakest = min(range(len(found)), key=lambda i: found[i][4])
                    least = found[weakest][4]
        for ap, pix, fit, user, _ in found:
            self.newfeature(ap, pix, fit, user)

    # ---------------------------------------------------------------- the fit

    def ready(self) -> list[EcFeature] | None:
        """The features ec_dofit fits: at least four and in more than one order, or None --
        and then the fit there was is gone."""
        use = [f for f in self.features if f.user is not None]
        if len(use) < 4 or len({f.order for f in use} | {self.features[0].order}) < 2:
            if self.fitted:
                self.ecf.surface, self.ecf.shift = None, 0.0
                self.newecf = True
            return None
        aps = [line.ap for line in self.lines]
        self.ecf.xmin, self.ecf.xmax = 1.0, float(self.npts)
        self.ecf.ymin, self.ecf.ymax = float(min(aps)), float(max(aps))
        return use

    def keep(self, use: list[EcFeature], deleted, rejected) -> None:
        """The end of ec_dofit: the features deleted in the fit go, the rejected stay."""
        gone = set()
        for feature, drop, out in zip(use, deleted, rejected, strict=True):
            feature.used = not out
            if drop:
                gone.add(id(feature))
        self.features = [f for f in self.features if id(f) not in gone]
        self.newecf = True

    def dofit(self, fixed: bool = False) -> bool:
        """ec_dofit with no graph: whether there was enough to fit."""
        use = self.ready()
        if use is None:
            return False
        _, w = self.ecf.fit([f.pix for f in use], [f.ap for f in use],
                            [f.user for f in use], np.ones(len(use)), fixed)
        self.keep(use, np.zeros(len(use), bool), w == 0)
        return True

    def doshift(self) -> tuple[float, float, int] | None:
        """ec_doshift: the mean of order * residual added to the shift; it, its scatter
        and how many features."""
        known = [f for f in self.features if f.user is not None]
        delta = [(f.user - self.fitpt(f.ap, f.pix)) * (f.order or 0)
                 for f in [f for f in known if _trusted(f)] or known]
        if not delta:
            return None
        mean = square = 0.0
        for value in delta:
            mean += value
            square += value * value
        mean, square = mean / len(delta), square / len(delta)
        self.ecf.shift += mean
        self.newecf = True
        return mean, math.sqrt(max(square - mean * mean, 0.0)), len(delta)

    def correlate(self) -> float:
        """ec_shift: order * (peak - feature) for every pair in an order, and the middle of
        where they crowd most: the shift the features share."""
        diff: list[float] = []
        count = max(5, self.maxfeatures // len(self.lines))
        for index, line in enumerate(self.lines):
            peaks = find_peaks(line.data, 0.0, int(self.minsep), 0, count, 0.0)
            here = [self.center(float(p), index) for p in peaks]
            here = [self.fitpt(line.ap, p) for p in here if p is not None]
            for feature in self.features:
                if feature.ap == line.ap:
                    diff += [(p - feature.fit) * (line.order or 0) for p in here]
        values = np.sort(np.array(diff, dtype=f32))
        if values.size <= NBIN:
            return 0.0 if not values.size else float(np.median(values))
        spread = values[NBIN:] - values[:-NBIN]
        i = int(np.argmin(spread))
        return float(f32(values[i] + spread[i] / f32(2)))

    def rms(self) -> float | None:
        """ec_rms."""
        res = [f.fit - f.user for f in self.features if f.user is not None and f.used]
        return math.sqrt(sum(r * r for r in res) / len(res)) if res else None


def recentred(ec: Echelle, shift: float, current: int = 0):
    """The features shifted by `shift` / order and centred there: those found, the sum of
    their pixel shifts, that of their redshifts, and where `current` is among them. Their
    `fit` is the old one still."""
    kept, pix_shift, z_shift, now = [], 0.0, 0.0, 0
    for i, feature in enumerate(ec.features, 1):
        index = ec.index(feature.ap)
        pix = ec.fit_to_pix(feature.fit + shift / (feature.order or 1), index)
        pix = ec.center(pix, index, feature.fwidth, feature.ftype)
        if pix is None:
            continue
        pix_shift += pix - feature.pix
        if feature.fit != 0:
            z_shift += (ec.fitpt(feature.ap, pix) - feature.fit) / feature.fit
        feature.pix = pix
        kept.append(feature)
        if current == i:
            now = len(kept)
    return kept, pix_shift, z_shift, now


# ------------------------------------------------------------------ the record


@dataclass
class EchelleRecord:
    """database/ec<image>: the features and the fit."""

    image: str
    features: list[EcFeature]
    ecf: OrderFit
    units: str = "Angstroms"
    coordlist: str = ""
    path: str = ""

    def multispec(self, aperture: int):
        """dc_ecms: the solution along one aperture, as the record of a curve: the surface
        at its order, divided by the order. With no surface, None."""
        from .database import Solution

        surface = self.ecf.surface
        if surface is None:
            return None
        order = self.ecf.order(aperture)
        rows = np.asarray(surface.coeff).reshape(surface.yorder, surface.xorder)
        y = (order - (surface.ymax + surface.ymin) / 2) * (2.0 / (surface.ymax - surface.ymin))
        coeffs = rows[0].copy()
        a, b = 1.0, y
        for i in range(1, surface.yorder):
            if i > 1:
                if surface.type == gsurfit.CHEBYSHEV:
                    c = 2 * y * b - a
                else:
                    c = ((2 * i - 1) * y * b - (i - 1) * a) / i
                a, b = b, c
            coeffs = coeffs + rows[i] * b
        here = [f for f in self.features if f.ap == aperture]
        # dc_gec writes them in the header with these digits, and reads them back
        curve = [float(surface.type), float(surface.xorder), float(f"{surface.xmin:.8g}"),
                 float(f"{surface.xmax:.8g}"), *(float(f"{c / order:.15g}") for c in coeffs)]
        return Solution(
            image=self.image, pixel=np.array([f.pix for f in here]),
            wavelength=np.array([np.nan if f.user is None else f.user for f in here]),
            fitted=np.array([f.fit for f in here]),
            used=np.array([f.used for f in here], bool),
            function=self.ecf.function, order=surface.xorder, units=self.units,
            aperture=aperture, section=f" - Ap {aperture}",
            extra={"curve": curve, "shift": self.ecf.shift / order, "beam": order})


def path_for(image: str, workdir: Path | str = ".") -> Path:
    from . import database

    return database.path_for(image, workdir, "ec")


def write_record(record: EchelleRecord, workdir: Path | str = ".") -> Path:
    """database/ec<image>, harwood's YAML: a record, in the place of the one there was."""
    from datetime import UTC, datetime

    import yaml

    ecf, surface = record.ecf, record.ecf.surface
    fit = {"function": ecf.function, "xorder": ecf.xorder, "yorder": ecf.yorder,
           "slope": ecf.slope or 1, "offset": ecf.offset, "shift": float(ecf.shift),
           "niterate": ecf.niterate, "low_reject": float(ecf.low),
           "high_reject": float(ecf.high)}
    used = [f for f in record.features if f.user is not None and f.used]
    if surface is not None:
        if used:
            fit["rms"] = round(math.sqrt(sum((f.fit - f.user) ** 2 for f in used)
                                         / len(used)), 6)
        fit["surface"] = [float(v) for v in gsurfit.save(surface)]
    document = {"task": "ecidentify", "image": record.image, "units": record.units,
                "coordlist": record.coordlist,
                "created": datetime.now(UTC).isoformat(timespec="seconds"), "fit": fit}
    lines = [
        "# harwood echelle dispersion solution.", "#",
        "# order = offset + slope * aperture; wavelength = f(pixel, order) / order, f the",
        "# surface below (its type, orders, limits and coefficients, as gsurfit saves them).",
        "# One line per feature: its aperture and order, the pixel it was measured at, the",
        "# wavelength it was matched to, what the fit gives there, its width and type, and",
        "# whether the fit used it.", "",
        yaml.safe_dump(document, sort_keys=False, allow_unicode=False).strip(), "",
        "features:" if record.features else "features: []",
        "#  ap  order  pixel         wavelength        fitted            fwidth  type  used"]
    for f in record.features:
        user = ".nan" if f.user is None else f"{f.user:.8f}"
        lines.append(f"  - [{f.ap:3d}, {f.order if f.order is not None else 'null':>4}, "
                     f"{f.pix:13.7f}, {user:>16}, {f.fit:16.8f}, {float(f.fwidth):g}, "
                     f"{f.ftype}, {'true' if f.used else 'false'}]")
    destination = path_for(record.image, workdir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination


def read_record(image: str, workdir: Path | str = ".") -> EchelleRecord:
    """database/ec<image>, harwood's or IRAF's own."""
    from . import advice, database

    path = path_for(image, workdir)
    if not path.exists():
        advice.fail(f"no echelle dispersion solution for '{image}'. Looked for {path}.",
                    "run ecidentify on the arc first; its solution goes in "
                    "database/ec<arc>.", FileNotFoundError)
    text = path.read_text(encoding="utf-8", errors="replace")
    if any(line.startswith("begin") for line in text.splitlines()):
        return _iraf_record(path, text, database._root(str(image)))
    document = database._parsed(text.strip())
    fit = document.get("fit", {})
    ecf = OrderFit(fit.get("function", "chebyshev"), int(fit.get("xorder", 2)),
                   int(fit.get("yorder", 2)), int(fit.get("niterate", 0)),
                   float(fit.get("low_reject", 3)), float(fit.get("high_reject", 3)),
                   int(fit.get("slope", 1)), int(fit.get("offset", 0)),
                   float(fit.get("shift", 0)))
    if fit.get("surface"):
        _restore(ecf, fit["surface"])
    features = [EcFeature(int(ap), None if order is None else int(order), float(pix),
                          float(fitted), None if math.isnan(float(user)) else float(user),
                          float(width), str(kind), bool(used))
                for ap, order, pix, user, fitted, width, kind, used
                in document.get("features") or []]
    return EchelleRecord(str(document.get("image", image)), features, ecf,
                         document.get("units", "Angstroms") or "Angstroms",
                         document.get("coordlist", "") or "", str(path))


def _restore(ecf: OrderFit, saved) -> None:
    ecf.surface = gsurfit.restore([float(v) for v in saved])
    s = ecf.surface
    ecf.function = FUNCTIONS[s.type - 1]
    ecf.xorder, ecf.yorder = s.xorder, s.yorder
    ecf.xmin, ecf.xmax, ecf.ymin, ecf.ymax = s.xmin, s.xmax, s.ymin, s.ymax


def _iraf_record(path: Path, text: str, name: str) -> EchelleRecord:
    """The last `begin ecidentify <name>` of an IRAF file, as dtlocate finds it."""
    blocks = [b for b in text.split("\nbegin") if "ecidentify" in b.split("\n", 1)[0]]
    named = [b for b in blocks if b.split("\n", 1)[0].split()[-1] == name] or blocks
    rows = [line.split() for line in named[-1].splitlines()[1:]
            if line.strip() and not line.lstrip().startswith("#")]
    values: dict[str, str] = {}
    features, saved = [], []
    i = 0
    while i < len(rows):
        key, rest = rows[i][0], rows[i][1:]
        i += 1
        if key == "features":
            for row in rows[i:i + int(rest[0])]:
                user = None if row[4] == "INDEF" else float(row[4])
                order = None if row[1] == "INDEF" else int(row[1])
                features.append(EcFeature(
                    int(row[0]), order, float(row[2]), float(row[3]), user, float(row[5]),
                    "absorption" if row[6] == "2" else "emission",
                    not (len(row) > 7 and row[7] == "0")))
            i += int(rest[0])
        elif key == "coefficients":
            saved = [float(row[0]) for row in rows[i:i + int(rest[0])]]
            i += int(rest[0])
        else:
            values[key] = " ".join(rest)
    ecf = OrderFit(slope=int(values.get("slope", 1)), offset=int(values.get("offset", 0)),
                   shift=float(values.get("shift", 0)),
                   niterate=int(values.get("niterate", 0)),
                   low=float(values.get("lowreject", 3)),
                   high=float(values.get("highreject", 3)))
    if saved:
        _restore(ecf, saved)
    return EchelleRecord(values.get("image", name), features, ecf,
                         values.get("units", "Angstroms"), path=str(path))
