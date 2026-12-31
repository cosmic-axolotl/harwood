"""IRAF's apextract (noao.twodspec.apextract), ported: find, resize, trace,
background and extraction.

From iraf-community 2.18: apgetdata.x (the profile across the slit),
peaks.x and apfind.x (finding), apcenter.x with xtools center1d (centring),
aprecenter.x (moving apertures taken from a reference frame),
apylevel.x and apresize.x (aperture limits), aptrace.x (tracing),
apskyeval.x (background), apextract.x (the sum with fractional edge pixels),
approfile.x and apvariance.x (variance weighting and cleaning).

The frame is handled as IRAF handles it: with the aperture axis across and
the dispersion axis along. DISPAXIS=1 means the dispersion runs along the
image lines (x), so the apertures sit along y; DISPAXIS=2 the other way.
Positions are 1-based throughout.

Single precision where IRAF decides with it -- the edge weights, the sums,
the centring. The trace and background fits go through core.icfit, IRAF's
icfit, in double.

Not ported: fit2d (Marsh) profiles, subapertures.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from . import advice, icfit
from .asi import Interpolant
from .center1d import center1d
from .dq import NO_DATA
from .nlfit import square

f32 = np.float32
MAX_REAL = 3.4028235e38


def nint(value) -> int:
    """SPP's nint: half away from zero."""
    v = float(value)
    return int(np.floor(v + 0.5)) if v >= 0 else -int(np.floor(-v + 0.5))


def frame(data: np.ndarray, dispaxis: int) -> np.ndarray:
    """The frame as [dispersion, aperture axis], single precision."""
    data = np.asarray(data, dtype=f32)
    return data.T.copy() if dispaxis == 1 else data


def between(apertures, line: int, npts: int, buffer: float = 1.0) -> np.ndarray:
    """ap_gscatter1: which pixels of a line are outside every aperture and `buffer` of it."""
    free = np.ones(npts, dtype=bool)
    reach = f32(f32(buffer) + f32(0.5))
    for ap in apertures:
        centre = f32(f32(ap.centre) + f32(ap.trace(float(line))))
        low = max(1, int(f32(centre + f32(ap.low)) - reach))
        high = min(npts, int(f32(centre + f32(ap.high)) + reach))
        free[low - 1:max(high, low - 1)] = False
    return free


def scattered(frame: np.ndarray, apertures, across: icfit.FitSpec,
              along: icfit.FitSpec | None = None, buffer: float = 1.0) -> np.ndarray:
    """ap_scatter and ap_smooth: the light between the apertures, as a surface.

    Each line is fitted across the dispersion by `across`, over the pixels outside the
    apertures; then, with `along`, each column of those fits along it. `frame` is
    [dispersion, aperture axis], and so is the surface."""
    lines, npts = frame.shape
    x = np.arange(1.0, npts + 1)
    surface = np.empty((lines, npts), dtype=f32)
    for i in range(lines):
        free = between(apertures, i + 1, npts, buffer)
        found = icfit.fit(x[free], frame[i, free], across, xrange=(1.0, float(npts))) \
            if free.any() else None
        if found is None or found.model is None:
            raise ValueError(f"line {i + 1}: {free.sum()} pixels are left between the "
                             "apertures, too few to fit")
        # ap_cveval keeps to the range fitted; without the smoothing, cvvector does not
        surface[i] = found(x if along is None else np.clip(x, *icfit.cv_range(
            x[free], across, (1.0, float(npts)))))
    if along is None:
        return surface
    y = np.arange(1.0, lines + 1)
    for j in range(npts):
        surface[:, j] = icfit.fit(y, surface[:, j].astype(float), along,
                                  xrange=(1.0, float(lines)))(y)
    return surface


# ------------------------------------------------------------------ apertures

@dataclass
class Trace:
    """The trace: a fit of the aperture centre's offset along the
    dispersion, evaluated clamped to its range as ap_cveval does."""

    fit: icfit.Fit | None = None
    xmin: float = 1.0
    xmax: float = 1.0
    span: tuple[float, float] | None = None  # what it was fitted over; None, the frame

    def __call__(self, position):
        position = np.clip(np.asarray(position, dtype=float), self.xmin, self.xmax)
        if self.fit is None or self.fit.model is None:
            return np.zeros(np.shape(position)) + 0.0
        return self.fit(position)

    def at(self, line: int) -> float:
        """The trace at one whole line. A frame's lines are asked one by one, so they are
        worked out together."""
        known = self.__dict__.get("_lines")
        key = (self.fit, self.xmin, self.xmax)
        if known is None or line >= len(known[1]) or any(
                a is not b for a, b in zip(known[0], key, strict=True)):
            known = (key, self(np.arange(max(2 * line, 1024) + 1.0)))
            self.__dict__["_lines"] = known
        return known[1][line]


@dataclass
class Aperture:
    """One aperture: AP_ID, AP_CEN, AP_LOW and AP_HIGH along the aperture
    axis, the line it was defined at, its trace and its background fit."""

    number: int
    centre: float
    low: float = -5.0
    high: float = 5.0
    line: float = 1.0
    trace: Trace = field(default_factory=Trace)
    background: icfit.FitSpec = field(default_factory=lambda: icfit.FitSpec(
        function="chebyshev", order=1, sample="-10:-6,6:10", naverage=-3,
        niterate=0, low_reject=3.0, high_reject=3.0, grow=0.0))
    beam: int | None = None
    title: str = ""

    def centre_at(self, position) -> np.ndarray:
        return self.centre + self.trace(position)

    def background_limits(self, length: int) -> tuple[float, float]:
        """ap_icset: the range the background sample reaches, xmin and xmax."""
        x1, x2 = self.low, self.high
        text = self.background.sample.replace(":", ",")
        for piece in text.split(","):
            piece = piece.strip()
            if piece == "*":
                x1, x2 = min(x1, -length), max(x2, length)
            else:
                try:
                    value = float(piece)
                except ValueError:
                    continue
                x1, x2 = min(x1, value), max(x2, value)
        return x1, x2


def to_record(ap: Aperture) -> dict:
    """An aperture as database/ap<image> keeps it: enough to use it again on
    another frame -- the trace as the points it was fitted to, the fit's
    parameters and the points deleted by hand, so refitting gives back the
    same curve, as an identify solution is kept."""
    bg = ap.background

    def g(value):           # ap_dbwrite's %g of a real: what a reference reads back
        return float(f"{float(f32(value)):.7g}")

    record = {"number": ap.number, "centre": g(ap.centre), "low": g(ap.low),
              "high": g(ap.high),
              "line": float(ap.line),
              **({"beam": int(ap.beam)} if ap.beam not in (None, ap.number) else {}),
              **({"title": ap.title} if ap.title else {}),
              "background": {"function": bg.function, "order": bg.order,
                             "sample": bg.sample, "naverage": bg.naverage,
                             "niterate": bg.niterate, "low_reject": bg.low_reject,
                             "high_reject": bg.high_reject, "grow": bg.grow},
              "trace": {"xmin": ap.trace.xmin, "xmax": ap.trace.xmax,
                        **({"span": list(ap.trace.span)} if ap.trace.span else {})}}
    fit = ap.trace.fit
    if fit is not None and fit.model is not None:
        spec = fit.spec
        record["trace"].update({
            "function": spec.function, "order": spec.order, "sample": spec.sample,
            "naverage": spec.naverage, "niterate": spec.niterate,
            "low_reject": spec.low_reject, "high_reject": spec.high_reject,
            "grow": spec.grow, "x": [float(v) for v in fit.x],
            "y": [float(v) for v in fit.y],
            "deleted": [int(i) for i in np.flatnonzero(fit.deleted)]})
    return record


def from_record(record: dict, length: int) -> Aperture:
    """to_record backwards; `length` is the frame's along the dispersion,
    the range a trace is fitted over."""
    background = icfit.FitSpec(**record["background"]) if isinstance(
        record.get("background"), dict) else icfit.FitSpec(
        function="chebyshev", order=1, sample=str(record.get("background", "-10:-6,6:10")),
        naverage=-3, niterate=0, low_reject=3.0, high_reject=3.0, grow=0.0)
    saved = record.get("trace") or {}
    span = tuple(float(v) for v in saved["span"]) if saved.get("span") else None
    trace = Trace(None, float(saved.get("xmin", 1.0)), float(saved.get("xmax", 1.0)), span)
    if "x" in saved:
        spec = icfit.FitSpec(**{k: saved[k] for k in (
            "function", "order", "sample", "naverage", "niterate", "low_reject",
            "high_reject", "grow")})
        x = np.asarray(saved["x"], dtype=float)
        deleted = np.zeros(x.size, dtype=bool)
        deleted[np.asarray(saved.get("deleted", []), dtype=int)] = True
        trace.fit = icfit.fit(x, np.asarray(saved["y"], dtype=float), spec,
                              deleted=deleted, xrange=span or (1.0, float(length)))
    return Aperture(int(record["number"]), float(record["centre"]), float(record["low"]),
                    float(record["high"]), float(record.get("line", 1.0)), trace,
                    background, record.get("beam"), str(record.get("title", "")))


def iraf_records(text: str) -> list[dict]:
    """ap_dbread: the apertures of IRAF's own database/ap<image>, as to_record writes them.
    A trace is kept there as its curve, not as the points it was fitted to, so points are
    taken along the curve, enough to give it back."""
    from .dispcor import Curve

    functions = {1: "chebyshev", 2: "legendre", 3: "spline3", 4: "spline1"}
    records = []
    for block in re.split(r"^(?=begin\s+aperture\s)", text, flags=re.M)[1:]:
        lines = [line.strip() for line in block.splitlines()]
        field_ = {}
        for i, line in enumerate(lines[1:], 1):
            key, _, value = line.partition("\t" if "\t" in line else " ")
            if key and key not in field_:
                field_[key] = value.strip()
            if key == "curve":
                n = int(field_["curve"])
                curve = [float(v) for v in " ".join(lines[i + 1:]).split()[:n]]
                break
        else:
            curve = []
        axis = int(field_.get("axis", 1))

        def along(key, axis=axis, field_=field_):
            return [float(v) for v in field_[key].split()[:2]][axis - 1]

        record = {"number": int(field_["aperture"]), "centre": along("center"),
                  "low": along("low"), "high": along("high"),
                  "line": along("center", 3 - axis)}
        if int(field_.get("beam", record["number"])) != record["number"]:
            record["beam"] = int(field_["beam"])
        if field_.get("title"):
            record["title"] = field_["title"]
        if "background" in field_:
            record["background"] = {
                "function": field_["function"], "sample": field_["sample"],
                **{k: int(float(field_[k])) for k in ("order", "naverage", "niterate")},
                **{k: float(field_[k]) for k in ("low_reject", "high_reject", "grow")}}
        if len(curve) > 4:
            kind, order, low, high = int(curve[0]), int(curve[1]), curve[2], curve[3]
            evaluate = Curve.from_saved(curve)
            x = np.linspace(low, high, max(20, 12 * (order + 3)))
            record["trace"] = {
                "xmin": low, "xmax": high, "span": [low, high], "function": functions[kind],
                "order": order, "sample": "*", "naverage": 1, "niterate": 0,
                "low_reject": 3.0, "high_reject": 3.0, "grow": 0.0,
                "x": [float(v) for v in x], "y": [float(evaluate(v)) for v in x]}
        records.append(record)
    return records


def recenter(apertures: list[Aperture], profile, line: int, width: float = 5.0,
             radius: float = 10.0, threshold: float = 0.0, aprecenter: str = "",
             npeaks: float | None = None, shift: bool = True) -> tuple[int, float | None]:
    """ap_recenter: move apertures taken from another frame onto this one's
    profile. Each aperture's centre at `line` is centred with center1d; with
    `shift` (IRAF's default) every aperture moves by the median of those
    moves -- of the `npeaks` brightest, among the apertures `aprecenter`
    names -- keeping their spacing; without it, each moves by its own.
    Returns how many moved and, with shift, by how much."""
    from . import ranges

    naps = len(apertures)
    if naps < 1:
        return 0, None
    if npeaks is None:
        npeaks_n = naps
    elif npeaks < 1:
        npeaks_n = int(max(1.0, npeaks * naps))
    else:
        npeaks_n = int(npeaks)
    data = np.asarray(profile, dtype=f32)
    npts = data.size
    if npeaks_n == naps and not shift:
        moved = 0
        for ap in apertures:
            offset = f32(ap.trace(np.array([float(line)]))[0])
            centre = center1d(float(f32(f32(ap.centre) + offset)), data, width,
                              "emission", radius, threshold)
            if centre is not None:
                ap.centre = float(f32(f32(centre) - offset))
                moved += 1
        return moved, None
    wanted = ranges.parse(aprecenter)
    found = []                                      # (-peak, delta, index)
    for i, ap in enumerate(apertures):
        if ap.number not in wanted:
            continue
        offset = f32(ap.trace(np.array([float(line)]))[0])
        centre = f32(f32(ap.centre) + offset)
        c = center1d(float(centre), data, width, "emission", radius, threshold)
        if c is not None:
            k = max(1, min(npts, int(c + 0.5)))
            found.append((-float(data[k - 1]), float(f32(f32(c) - centre)), i))
    if not found or npeaks_n <= 0:
        return 0, None
    if npeaks_n < len(found):
        found = sorted(found, key=lambda item: item[0])[:npeaks_n]      # xt_sort3
    if shift:
        deltas = np.sort(np.array([d for _, d, _ in found], dtype=f32))
        j = deltas.size
        delta = float(f32((deltas[j // 2 - 1] + deltas[j // 2]) / f32(2))) if j % 2 == 0 \
            else float(deltas[j // 2])                                   # asokr
        for ap in apertures:
            ap.centre = float(f32(f32(ap.centre) + f32(delta)))
        return naps, delta
    for _, delta, i in found:
        apertures[i].centre = float(f32(f32(apertures[i].centre) + f32(delta)))
    return len(found), None


# ---------------------------------------------------------------- the profile

def getdata(data: np.ndarray, line: int | None = None, nsum: int = 10):
    """ap_getdata on a [dispersion, aperture] frame: the sum (nsum > 0) or
    median (nsum < 0) of |nsum| lines around `line`. Returns (profile, line)."""
    length = data.shape[0]
    line = length // 2 if line is None else max(1, min(length, int(line)))
    n = max(1, abs(nsum))
    i = max(1, line - n // 2)
    j = min(length, i + n - 1)
    i = max(1, j - n + 1)
    rows = np.asarray(data[i - 1:j], dtype=f32)
    if rows.shape[0] < 3 or nsum > 0:
        out = np.zeros(data.shape[1], dtype=f32)
        for row in rows:
            out = (out + row).astype(f32)
        return out, line
    return np.array([_amed(rows[:, k]) for k in range(rows.shape[1])], dtype=f32), line


def _amed(values):
    """amed: the (n + 1) / 2-th smallest value."""
    v = np.sort(np.asarray(values, dtype=f32))
    return f32(v[(v.size + 1) // 2 - 1])


# -------------------------------------------------------------------- finding

def find_peaks(data, contrast: float, edge: int, nmax: int, separation: float,
               threshold: float) -> list[int]:
    """peaks.x find_peaks with no previous peaks: positions (1-based) of up
    to nmax local maxima, strongest first, none within `separation` of a
    stronger one."""
    d = np.asarray(data, dtype=f32)
    npts = d.size
    x = [i for i in range(edge + 1, npts - edge + 1)
         if d[i - 1] >= threshold and _is_local_max(i, d)]
    y = [d[i - 1] for i in x]
    if x and contrast > 0:
        limit = contrast * max(y)
        keep = [k for k in range(len(x)) if y[k] < limit]
        x, y = [x[k] for k in keep], [y[k] for k in keep]
    rank = sorted(range(len(x)), key=lambda k: -y[k])
    alive = [True] * len(x)
    if separation > 0:
        for a in range(len(rank) - 1):
            if not alive[rank[a]]:
                continue
            for b in range(a + 1, len(rank)):
                if alive[rank[b]] and abs(x[rank[a]] - x[rank[b]]) < separation:
                    alive[rank[b]] = False
    out: list[int] = []
    for k in rank:
        if alive[k] and len(out) < nmax:
            out.append(x[k])
    return out


def _is_local_max(index: int, d) -> bool:
    """is_local_max, its loop bug included: the right-hand scan runs to the
    first different value even past the end, which here is the end."""
    npts = d.size
    value = d[index - 1]
    i = index - 1
    nleft = 0
    while i >= 1:
        if d[i - 1] != value:
            break
        nleft += 1
        i -= 1
    j = index + 1
    nright = 0
    while j <= npts:
        if d[j - 1] != value:
            break
        nright += 1
        j += 1
    if i == 0 and j > npts:
        return False
    if i == 0:
        return not (j <= npts and d[j - 1] > value)
    if j > npts:
        return not d[i - 1] > value
    if d[i - 1] > value or d[j - 1] > value:
        return False
    return (nleft - nright) in (0, 1)


def find(profile, nfind: int, minsep: float = 5.0, width: float = 5.0,
         radius: float = 10.0, threshold: float = 0.0,
         order: str = "increasing") -> list[float]:
    """ap_find: the centres (1-based) of up to nfind spectra, numbered in
    `order`. A negative nfind divides the profile evenly instead."""
    npts = profile.size
    if nfind == 0:
        return []
    if nfind > 0:
        peaks = find_peaks(profile, 0.0, 1, nfind + 2, minsep, -MAX_REAL)
        centres: list[float] = []
        for peak in peaks:
            if len(centres) >= nfind:
                break
            c = center1d(float(peak), profile, width, "emission", radius, threshold)
            if c is not None:
                centres.append(c)
    else:
        step = float(npts) / abs(nfind)
        centres = [(i - 0.5) * step for i in range(1, abs(nfind) + 1)]
    return sorted(centres, reverse=(order == "decreasing"))


# ------------------------------------------------------------------- resizing

def ylevel(profile, centre: float, level: float, peak: bool = True, bkg: bool = True,
           grow: float = 0.0, low: float = -MAX_REAL, high: float = MAX_REAL):
    """ap_ylevel: the aperture limits where the profile falls to `level`
    (of the peak, if `peak`), above a straight background between the
    minima either side (if `bkg`). Returns (low, high), unchanged where the
    level is never crossed."""
    d = np.concatenate(([f32(0)], np.asarray(profile, dtype=f32)))   # 1-based
    npts = d.size - 1
    centre = f32(centre)  # type: ignore[assignment]
    if centre < 1 or centre >= npts or level is None:
        return low, high
    if bkg:
        i1 = nint(centre)
        i2 = max(1, nint(centre + f32(max(low, -MAX_REAL))))
        k1 = i1
        while k1 > i2 and d[k1] <= d[k1 - 1]:
            k1 -= 1
        while k1 > i2 and d[k1] >= d[k1 - 1]:
            k1 -= 1
        i2 = min(npts, nint(centre + f32(min(high, MAX_REAL))))
        k2 = i1
        while k2 < i2 and d[k2] <= d[k2 + 1]:
            k2 += 1
        while k2 < i2 and d[k2] >= d[k2 + 1]:
            k2 += 1
        a = d[k1]
        b = f32((d[k2] - d[k1]) / f32(k2 - k1)) if k2 != k1 else f32(0)
    else:
        k1 = int(centre)
        a = b = f32(0)

    def level_at(k):
        return f32(d[k] - a - b * f32(k - k1))

    i1 = int(centre)
    i2 = i1 + 1
    y1, y2 = level_at(i1), level_at(i2)
    y = f32(y1 * (f32(i2) - centre) + y2 * (centre - f32(i1)))
    ycut = f32(level * y) if peak else f32(level)
    above = y > ycut
    j1 = i1
    while j1 >= 1:
        y1 = level_at(j1)
        if (y1 <= ycut) if above else (y1 >= ycut):
            break
        j1 -= 1
    if j1 >= 1:
        j2 = j1 + 1
        y2 = level_at(j2)
        x = f32((ycut + y2 * f32(j1) - y1 * f32(j2)) / (y2 - y1) - centre)
        low = max(low, float((1.0 + grow) * x))
    j2 = i2
    while j2 <= npts:
        y2 = level_at(j2)
        if (y2 <= ycut) if above else (y2 >= ycut):
            break
        j2 += 1
    if j2 <= npts:
        j1 = j2 - 1
        y1 = level_at(j1)
        x = f32((ycut + y2 * f32(j1) - y1 * f32(j2)) / (y2 - y1) - centre)
        high = min(high, float((1.0 + grow) * x))
    return low, high


def resize(apertures: list[Aperture], profile, line: int, llimit=None, ulimit=None,
           level: float | None = 0.1, peak: bool = True, bkg: bool = True,
           grow: float = 0.0, avglimits: bool = False) -> None:
    """ap_resize, in place."""
    npts = profile.size
    llimit = -npts if llimit is None else llimit
    ulimit = npts if ulimit is None else ulimit
    llimit, ulimit = min(llimit, ulimit), max(llimit, ulimit)
    if level is None:
        for ap in apertures:
            ap.low, ap.high = llimit, ulimit
        return
    for ap in apertures:
        centre = ap.centre + float(ap.trace(line))
        low, high = ylevel(profile, centre, level, peak, bkg, grow, llimit, ulimit)
        ap.low, ap.high = min(low, high), max(low, high)
    if avglimits and apertures:
        low = sum(ap.low for ap in apertures) / len(apertures)
        high = sum(ap.high for ap in apertures) / len(apertures)
        for ap in apertures:
            ap.low, ap.high = low, high


# -------------------------------------------------------------------- tracing

@dataclass
class Traced:
    positions: np.ndarray       # along the dispersion
    centres: np.ndarray         # across, absolute
    lost: list[int]             # dispersion positions where the trace was lost


def trace(data: np.ndarray, dispaxis: int, apertures: list[Aperture], line: int,
          step: int = 10, nsum: int = 10, nlost: int = 3, width: float = 5.0,
          radius: float = 10.0, threshold: float = 0.0,
          spec: icfit.FitSpec | None = None) -> list[Traced]:
    """ap_trace: follow each aperture with center1d from `line` outwards
    and fit its offset from the aperture centre (ic_fit, function etc. in
    `spec`). Sets each aperture's trace; returns the traced points."""
    spec = spec or icfit.FitSpec(function="legendre", order=2, sample="*", naverage=1,
                                 niterate=0, low_reject=3.0, high_reject=3.0, grow=0.0)
    nsum = max(1, abs(nsum))
    if dispaxis == 2:
        points = _ltrace(np.asarray(data, dtype=f32), apertures, line, step, nsum,
                         nlost, width, radius, threshold)
        length = data.shape[0]
    else:
        points = _ctrace(np.asarray(data, dtype=f32), apertures, line, step, nsum,
                         nlost, width, radius, threshold)
        length = data.shape[1]
    out = []
    for ap, (positions, centres, lost) in zip(apertures, points, strict=True):
        out.append(Traced(positions, centres, lost))
        if positions.size < 2:
            continue
        offsets = centres - ap.centre
        fit = icfit.fit(positions, offsets, spec, xrange=(1.0, float(length)))
        ap.trace = Trace(fit, *icfit.cv_range(positions, spec, (1.0, float(length))))
    return out


def _ltrace(data, apertures, start, step, nsum, nlost, width, radius, threshold):
    """ap_ltrace: dispersion along the lines' perpendicular (DISPAXIS=2),
    each step the sum of nsum image lines."""
    ny, nx = data.shape
    istart = (start - 1) // step + 1
    ntrace = istart + (ny - start) // step
    lines = [start + (i - istart) * step for i in range(1, ntrace + 1)]
    found = [[None] * ntrace for _ in apertures]
    lostat: list[list[int]] = [[] for _ in apertures]

    def summed(line):
        line1 = max(1, line - nsum // 2)
        line2 = min(ny, line1 + nsum - 1)
        line1 = max(1, line2 - nsum + 1)
        out = np.zeros(nx, dtype=f32)
        for row in data[line1 - 1:line2]:
            out = (out + row).astype(f32)
        return out

    for direction in (+1, -1):
        xc = [ap.centre + float(ap.trace(start)) for ap in apertures]
        lost = [0] * len(apertures)
        indices = range(istart, ntrace + 1) if direction > 0 else range(istart - 1, 0, -1)
        for i in indices:
            vector = summed(lines[i - 1])
            for j in range(len(apertures)):
                if lost[j] >= nlost:
                    continue
                c = center1d(xc[j], vector, width, "emission", radius, threshold)
                if c is None:
                    lost[j] += 1
                    lostat[j].append(lines[i - 1])
                else:
                    lost[j] = 0
                    xc[j] = c
                    found[j][i - 1] = c
    out = []
    for j in range(len(apertures)):
        keep = [i for i in range(ntrace) if found[j][i] is not None]
        out.append((np.array([lines[i] for i in keep], dtype=float),
                    np.array([found[j][i] for i in keep], dtype=float), lostat[j]))
    return out


def _ctrace(data, apertures, start, step, nsum, nlost, width, radius, threshold):
    """ap_ctrace: dispersion along the lines (DISPAXIS=1), each step the sum
    of nsum columns over a scrolling buffer of 5 x width lines."""
    ny, nx = data.shape
    nlines = int(5 * width)
    istart = (start - 1) // step + 1
    ntrace = istart + (nx - start) // step
    cols = [start + (i - istart) * step for i in range(1, ntrace + 1)]
    out = []
    line1 = line2 = 0
    for ap in apertures:
        found = [None] * ntrace
        lostat = []
        for direction in (+1, -1):
            lost = 0
            yc = f32(ap.centre + float(ap.trace(start)))
            indices = range(istart, ntrace + 1) if direction > 0 else range(istart - 1, 0, -1)
            for i in indices:
                if lost >= nlost:
                    continue
                if (yc - line1) < width or (line2 - yc) < width:
                    line1 = max(1, int(yc + f32(0.5) - f32(nlines // 2)))
                    line2 = min(ny, line1 + nlines - 1)
                    line1 = max(1, line2 - nlines + 1)
                col = cols[i - 1]
                col1 = max(1, col - nsum // 2)
                col2 = min(nx, col1 + nsum - 1)
                col1 = max(1, col2 - nsum + 1)
                vector = np.zeros(line2 - line1 + 1, dtype=f32)
                for column in data[line1 - 1:line2, col1 - 1:col2].T:
                    vector = (vector + column).astype(f32)
                c = center1d(float(yc - f32(line1) + f32(1)), vector, width, "emission",
                             radius, threshold)
                if c is None:
                    lost += 1
                    lostat.append(col)
                else:
                    lost = 0
                    yc = f32(f32(c) + f32(line1) - f32(1))
                    found[i - 1] = float(yc)
        keep = [i for i in range(ntrace) if found[i] is not None]
        out.append((np.array([cols[i] for i in keep], dtype=float),
                    np.array([found[i] for i in keep], dtype=float), lostat))
    return out


# ----------------------------------------------------------------- extraction

@dataclass
class Extracted:
    spec: np.ndarray            # the spectrum
    raw: np.ndarray | None      # unweighted, uncleaned (variance weighting)
    sky: np.ndarray | None      # the background summed over the aperture
    sigma: np.ndarray | None    # IRAF's sigma, or the frame's variance's (section 12)
    log: list[str] = field(default_factory=list)
    dq: np.ndarray | None = None  # each line's DQ bits, with the frame's DQ
    strip: np.ndarray | None = None  # [across, dispersion], the lower edge first (strip)
    model: tuple | None = None  # (profile, each line's first pixel, sky), for apmodel


def _shifts(ap: Aperture, nb: int) -> np.ndarray:
    """The trace at every line, in single precision as ap_cveval gives it."""
    return ap.trace(np.arange(1.0, nb + 1)).astype(f32).astype(float)


def lines_off(ap: Aperture, nb: int, namax: int) -> int:
    """On how many of its lines the whole aperture is off a frame `namax` pixels across, as
    an echelle's first and last orders are. There is nothing to sum there: 0, as IRAF's."""
    at = ap.centre + _shifts(ap, nb)
    return int(np.count_nonzero((at + ap.high < 0) | (at + ap.low > namax + 1)))


def extract(data: np.ndarray, apertures: list[Aperture], background: str = "none",
            skybox: int = 1, weights: str = "none", pfit: str = "fit1d",
            clean: bool = False, saturation: float | None = None,
            readnoise: float = 0.0, gain: float = 1.0, lsigma: float = 4.0,
            usigma: float = 4.0, nclean: float = 0.5,
            niterate: int = 5, variance: np.ndarray | None = None,
            quality: np.ndarray | None = None, nsubaps: int = 1,
            strips: bool = False, polysep: float = 0.9,
            polyorder: int = 10, models: bool = False) -> list[Extracted]:
    """ap_extract on a [dispersion, aperture] frame. With the frame's
    `variance` (same orientation), sigma is what it gives through the same
    weights -- for a plain sum too, where IRAF has none; with its `quality`,
    each line's DQ is the bits of the pixels the aperture took. With
    `nsubaps`, each aperture is cut across into that many equal parts, each
    extracted on its own: the results come aperture by aperture, its parts
    in order. With `models`, each carries what core/apmodel.py builds the frame again
    from: its profile, times the gain, and its sky in electrons. With `strips`, each also
    carries IRAF's strip: the aperture's pixels shifted along the trace so that its lower
    edge is the first row."""
    if strips and nsubaps > 1 and (clean or weights == "variance"):
        raise ValueError("strips of subapertures with variance weights: IRAF builds every "
                         "part's strip from the first part's spectrum")
    if clean:
        weights = "variance"
    if pfit not in ("fit1d", "fit2d"):
        raise ValueError(f"pfit '{pfit}' is not one of fit1d, fit2d")
    nb, namax = data.shape
    interpbuf = 2                                   # II_LINEAR edges
    if weights == "none":
        gain_used, rdnoise = 1.0, 0.0
    else:
        gain_used, rdnoise = float(gain), float(readnoise)

    a1, a2, cmins, cmaxs = [], [], [], []
    for ap in apertures:
        shifts = _shifts(ap, nb)
        cmin, cmax = float(shifts.min()), float(shifts.max())
        off = lines_off(ap, nb, namax)
        if off > nb / 2:
            advice.fail(
                f"aperture {ap.number}, centred at {ap.centre:.1f} on line {ap.line:.0f}, is "
                f"off the frame on {off} of its {nb} lines: its trace goes from "
                f"{ap.centre + cmin:.0f} to {ap.centre + cmax:.0f}",
                "it is probably noise taken for a spectrum: look at it with apedit, delete "
                "it, or ask for fewer spectra (--nfind, dofibers's --fibers)")
        xmin, xmax = ap.low, ap.high
        if weights == "variance":
            xmin, xmax = xmin - 2, xmax + 2
        xmin, xmax = xmin - interpbuf, xmax + interpbuf
        if background != "none":
            bx1, bx2 = ap.background_limits(namax)
            xmin, xmax = min(xmin, bx1), max(xmax, bx2)
        a1.append(min(namax, max(1, nint(f32(ap.centre + xmin + cmin)))))
        a2.append(max(1, min(namax, nint(f32(ap.centre + xmax + cmax)))))
        cmins.append(cmin)
        cmaxs.append(cmax)
    amin, amax = min(a1), max(a2)
    dbuf = np.asarray(data[:, amin - 1:amax], dtype=f32)
    vbuf = None if variance is None else np.asarray(variance[:, amin - 1:amax], dtype=float)
    qbuf = None if quality is None else np.asarray(quality[:, amin - 1:amax])
    if weights == "variance" and gain_used != 1.0:
        dbuf = (dbuf * f32(gain_used)).astype(f32)
    c1 = amin

    results = []
    for k, ap in enumerate(apertures):
        if weights == "none":
            xmin = float(f32(f32(ap.centre + ap.low) - f32(interpbuf)))
            xmax = float(f32(f32(ap.centre + ap.high) + f32(interpbuf)))
            na1 = nint(xmax) - nint(xmin) + 1
            xs = np.array([nint(f32(xmin + f32(s))) for s in _shifts(ap, nb)])
        elif pfit == "fit2d":
            # Marsh's profile follows the trace line by line, with two pixels
            # either side for its overlapping polynomials.
            xmin = float(f32(f32(f32(ap.centre + ap.low) - f32(2)) - f32(interpbuf)))
            xmax = float(f32(f32(f32(ap.centre + ap.high) + f32(2)) + f32(interpbuf)))
            na1 = nint(xmax) - nint(xmin) + 1
            xs = np.array([nint(f32(xmin + f32(s))) for s in _shifts(ap, nb)])
        else:
            xmin = float(f32(ap.centre + ap.low + cmins[k])) - interpbuf
            xmax = float(f32(ap.centre + ap.high + cmaxs[k])) + interpbuf
            na1 = nint(xmax) - nint(xmin) + 1
            xs = np.full(nb, nint(xmin))
        sbuf = svar = specsky = None
        if background != "none":
            sbuf, svar, specsky = skyeval(ap, dbuf, c1, xs, na1, background, skybox,
                                          rdnoise, nsubaps)
        log: list[str] = []
        records: list | None = [[] for _ in range(nsubaps)] if vbuf is not None else None
        if weights == "none":
            spec = _sum(ap, dbuf, c1, xs, sbuf, na1, nsubaps)
            raw = sigma = None
        else:
            profile = _profile(ap, dbuf, c1, xs, sbuf, svar, na1, rdnoise, saturation,
                               clean, lsigma, usigma, niterate, log, polysep, polyorder)
            spec, raw, sigma = _variance(ap, dbuf, c1, xs, sbuf, svar, profile, na1,
                                         rdnoise, saturation, clean, lsigma, usigma,
                                         nclean, log, records, nsubaps)
            if gain_used != 1.0:
                g = f32(gain_used)
                spec, raw, sigma = (spec / g).astype(f32), (raw / g).astype(f32), \
                    (sigma / g).astype(f32)
                if specsky is not None:
                    specsky = (specsky / g).astype(f32)
        level = (None if vbuf is None or background == "none" else
                 _sky_level_variance(ap, vbuf, c1, xs, background, skybox))
        for i in range(nsubaps):
            part = (i + 1, nsubaps)
            sigma_i = None if sigma is None else sigma[i]
            if vbuf is not None:
                from_var = _error_from_variance(ap, dbuf, vbuf, c1, xs, level,
                                                records[i], part)
                # IRAF's -1 (no extraction on that line) stays; its sign for a
                # saturated line too.
                sigma_i = (from_var if sigma_i is None
                           else np.where(sigma_i == -1, -1.0,
                                         np.where(sigma_i < 0, -from_var, from_var))
                           ).astype(f32)
            lines_dq = None if qbuf is None else _line_quality(ap, qbuf, c1, xs, nb, part)
            strip = None
            if strips:
                low, high = _part_limits(ap, part)
                if weights == "none":
                    strip = _strip(ap, low, high, dbuf, c1, xs, sbuf, na1)
                else:
                    strip = _pstrip(ap, low, high, spec[0], profile, xs)
            results.append(Extracted(spec[i], None if raw is None else raw[i],
                                     None if specsky is None else specsky[i], sigma_i,
                                     log if i == 0 else [], lines_dq, strip))
        if models:
            shape = None if weights == "none" else (
                profile if gain_used == 1.0 else (profile * f32(gain_used)).astype(f32))
            results[-1].model = (shape, xs, sbuf)
    return results


def _part_limits(ap, part):
    """ap_output's limits of part (i, n) across the slit, in image pixels."""
    i, n = part
    low = f32(f32(ap.centre) + f32(ap.low))
    high = f32(f32(ap.centre) + f32(ap.high))
    step = f32(f32(high - low) / f32(n))
    low = f32(low + f32(f32(i - 1) * step))
    return low, f32(low + step)


def _strip(ap, aplow, aphigh, dbuf, c1, xs, sbuf, nx):
    """ap_strip: each line interpolated (linearly) so that the aperture's lower
    edge falls on the first row, the background taken off when there is one."""
    nb, nc = dbuf.shape
    na = int(f32(aphigh - aplow + f32(1)))
    low = f32(aplow - f32(c1) + f32(1))
    high = f32(aphigh - f32(c1) + f32(1))
    out = np.zeros((na, nb), dtype=f32)
    for iy in range(1, nb + 1):
        s = f32(ap.trace(iy))
        ix1 = max(1, nint(f32(low + s)) - 1)
        ix2 = min(nc, nint(f32(high + s)) + 1)
        nasi = ix2 - ix1 + 1
        if nasi < 3:
            continue
        asi = Interpolant("linear", dbuf[iy - 1, ix1 - 1:ix2])
        x = f32(f32(low + s) - f32(ix1) + f32(1))
        first = nint(f32(low + s)) - xs[iy - 1] + c1 - 2   # sbuf index of row 0, less 1
        for i in range(1, na + 1):
            if 1 <= x <= nasi:
                value = f32(asi(float(x)))
                if sbuf is not None:
                    k = first + i
                    value = f32(value - (sbuf[iy - 1, k] if 0 <= k < nx else f32(0)))
                out[i - 1, iy - 1] = value
            x = f32(x + f32(1))
    return out


def _pstrip(ap, aplow, aphigh, spec, profile, xs):
    """ap_pstrip: the fitted profile times the spectrum, interpolated so that
    the aperture's lower edge falls on the first row -- what variance weighting
    took the light to be, without the noise or the cosmic rays."""
    nb, nx = profile.shape
    na = int(f32(aphigh - aplow + f32(1)))
    out = np.zeros((na, nb), dtype=f32)
    for iy in range(1, nb + 1):
        asi = Interpolant("linear", (spec[iy - 1] * profile[iy - 1]).astype(f32))
        x = f32(aplow + f32(f32(ap.trace(iy)) - f32(xs[iy - 1]) + f32(1)))
        for ix in range(1, na + 1):
            # Beyond the profile IRAF reads past its fit; nothing is there.
            if 0 <= int(x) < asi.n + 1:
                out[ix - 1, iy - 1] = f32(asi(float(x)))
            x = f32(x + f32(1))
    return out


def _error_from_variance(ap, dbuf, vbuf, c1, xs, level, record, part=None):
    """sigma from the frame's variance, through the weights the spectrum was
    made with: the edge fractions of a plain sum, or variance weighting's
    final weights (`record`); plus the subtracted sky level's own
    uncertainty, (sum of the weights)^2 times its variance."""
    nb, nc = dbuf.shape
    out = np.zeros(nb)
    if record is not None and record:
        for iy, kept, weights in record:
            x1, x2, _, _, _ = _edges(ap, nc, c1, xs[iy - 1], iy)
            vpix, _ = _line_interp(vbuf[iy - 1].astype(f32), nc, c1, xs[iy - 1],
                                   x2 + f32(xs[iy - 1] - c1))
            v = sum(w * w * float(vpix[ix]) for w, ix in zip(weights, kept, strict=True))
            if level is not None:
                v += float(np.sum(weights)) ** 2 * level[iy - 1]
            out[iy - 1] = np.sqrt(max(v, 0.0))
        return out
    for iy in range(1, nb + 1):
        x1, x2, _, _, _ = _edges(ap, nc, c1, xs[iy - 1], iy, part)
        if x2 <= x1:
            continue
        _, whole, _, _, _ = _edges(ap, nc, c1, xs[iy - 1], iy)
        pix, asi = _line_interp(dbuf[iy - 1], nc, c1, xs[iy - 1],
                                whole + f32(xs[iy - 1] - c1))
        vpix, _ = _line_interp(vbuf[iy - 1].astype(f32), nc, c1, xs[iy - 1],
                               whole + f32(xs[iy - 1] - c1))
        ix1, ix2 = nint(x1), nint(x2)
        wt1, wt2 = edge_weights(asi, x1 + 1, x2 + 1)
        weights = {ix1: float(wt1)}
        weights[ix2] = weights.get(ix2, 0.0) + float(wt2)
        for ix in range(ix1 + 1, ix2):
            weights[ix] = 1.0
        v = sum(w * w * float(vpix[ix]) for ix, w in weights.items())
        if level is not None:
            v += sum(weights.values()) ** 2 * level[iy - 1]
        out[iy - 1] = np.sqrt(max(v, 0.0))
    return out


def _sky_level_variance(ap, vbuf, c1, xs, background, skybox):
    """The variance of the background skyeval subtracts under the aperture,
    line by line, propagated through what skyeval actually does: for 'fit',
    the linearly interpolated points it fits, grouped as icfit groups them
    (rg_wtbin, which drops a short last group) and fitted by weighted least
    squares, evaluated at the aperture's centre; for 'average', the integral
    of the interpolant over the sample, which weights its end pixels by the
    part of them inside; for 'median', the sample's mean variance over its
    number, times the lower median's inefficiency. Medians of groups
    (naverage below -1) are taken as means, times that inefficiency -- a
    little too much, the grouped points being interpolated and so correlated,
    which errs on the side of a larger error. Divided by skybox when lines
    were averaged."""
    from .combine import MEDIAN_EFFICIENCY

    # amedr, which skyeval's median and icfit's grouped medians both use, is
    # the lower median: of an even count it takes the lower middle value.
    table = MEDIAN_EFFICIENCY["lmedian"]

    def inefficiency(n):
        return table[n - 1] if 1 <= n <= len(table) else np.pi / 2

    nb, nc = vbuf.shape
    centre = f32(ap.centre)
    bx1, bx2 = ap.background_limits(10 ** 9)
    xmin = f32(centre + f32(min(ap.low, bx1)))
    xmax = f32(centre + f32(max(ap.high, bx2)))
    samples = _samples(ap.background.sample, ap.centre) or [(xmin, xmax)]
    out = np.zeros(nb)
    for iy in range(1, nb + 1):
        s = f32(ap.trace(iy))
        ix1 = max(c1, nint(f32(xmin + s)) - 1)
        ix2 = min(c1 + nc - 1, nint(f32(xmax + s)) + 1)
        nfit = ix2 - ix1 + 1
        if nfit < 3:
            continue
        line = vbuf[iy - 1, ix1 - c1:ix2 - c1 + 1]
        ranges = [(f32(max(f32(ix1), f32(a + s)) - f32(ix1) + f32(1)),
                   f32(min(f32(ix2), f32(b + s)) - f32(ix1) + f32(1))) for a, b in samples]
        weights = np.zeros(nfit)
        factor = 1.0
        if background == "fit":
            weights = _fit_weights(ap, ix1, nfit, s)
            if ap.background.naverage < -1:
                factor = inefficiency(-ap.background.naverage)
        elif background == "average":
            length = 0.0
            for a, b in ranges:
                if b - a > 0:
                    length += float(b - a)
                    for k in range(1, nfit + 1):
                        weights[k - 1] += _hat_integral(k, float(a), float(b))
            if length <= 0:
                continue
            weights /= length
        else:                                       # median, minimum
            members = [j for a, b in ranges for j in range(nint(a), nint(b) + 1)
                       if 1 <= j <= nfit]
            if not members:
                continue
            for j in members:
                weights[j - 1] += 1.0 / len(members)
            if background == "median":
                factor = inefficiency(len(members))
        out[iy - 1] = factor * float(np.sum(weights ** 2 * line)) / max(1, skybox)
    return out


def _hat_integral(k: int, a: float, b: float) -> float:
    """The integral over (a, b) of the linear interpolant's hat at sample k:
    how much pixel k weighs in asigrl's integral of a linear interpolant."""

    def cumulative(x):
        if x <= k - 1:
            return 0.0
        if x <= k:
            return (x - k + 1) ** 2 / 2
        if x <= k + 1:
            return 1.0 - (k + 1 - x) ** 2 / 2
        return 1.0

    return cumulative(b) - cumulative(a)


def _fit_weights(ap, ix1, nfit, s) -> np.ndarray:
    """How much each pixel of [ix1, ix1 + nfit) weighs in the fitted
    background at the aperture's centre, as skyeval fits it: points
    interpolated a fraction of a pixel off, grouped by icfit, fitted by
    weighted least squares (a spline taken as its constant term)."""
    spec = ap.background
    c = f32(f32(ap.centre) + s)
    a = f32(f32(ix1) + c - f32(int(c)))
    xv, rows = [], []
    for _ in range(nfit - 1):
        xv.append(nint(f32(1000.0) * f32(a - c)) / 1000.0)
        position = float(f32(a - f32(ix1) + f32(1)))         # 1-based into the line
        j = int(np.floor(position))
        frac = position - j
        row = np.zeros(nfit)
        if 1 <= j <= nfit:
            row[j - 1] += 1.0 - frac
        if 1 <= j + 1 <= nfit and frac > 0:
            row[j] += frac
        rows.append(row)
        a = f32(a + f32(1))
    xv = np.array(xv)
    rows = np.array(rows)
    groups = icfit._groups(icfit._runs(icfit.parse_sample(spec.sample, xv)), spec.naverage)
    if not groups:
        return np.zeros(nfit)
    xb = np.array([xv[g].mean() for g in groups])
    wb = np.array([float(g.size) for g in groups])
    gb = np.array([rows[g].mean(axis=0) for g in groups])  # each group, in pixels
    lo, hi = ap.background_limits(10 ** 9)
    order = 1 if spec.function in ("spline1", "spline3") else max(1, int(spec.order))
    order = min(order, len(groups))
    scale = (hi - lo) / 2 if hi > lo else 1.0
    t = (xb - (hi + lo) / 2) / scale
    t0 = (0.0 - (hi + lo) / 2) / scale
    vander = (np.polynomial.chebyshev.chebvander if spec.function == "chebyshev"
              else np.polynomial.legendre.legvander)
    design = vander(t, order - 1)
    at_centre = vander(np.array([t0]), order - 1)[0]
    normal = design.T @ (design * wb[:, None])
    coefficients = at_centre @ np.linalg.pinv(normal) @ (design.T * wb)  # per group
    return coefficients @ gb


def _line_quality(ap, qbuf, c1, xs, nb, part=None):
    """Each line's DQ: the bits of every pixel the aperture (or subaperture) touched."""
    nc = qbuf.shape[1]
    out = np.zeros(nb, dtype=np.int64)
    for iy in range(1, nb + 1):
        x1, x2, _, _, _ = _edges(ap, nc, c1, xs[iy - 1], iy, part)
        if x2 <= x1:
            out[iy - 1] = NO_DATA
            continue
        first = max(0, nint(x1) + xs[iy - 1] - c1 - 1)
        last = min(nc - 1, nint(x2) + xs[iy - 1] - c1 - 1)
        if last >= first:
            out[iy - 1] = int(np.bitwise_or.reduce(qbuf[iy - 1, first:last + 1]
                                                    .astype(np.int64)))
    return out


def _edges(ap, nc, c1, xs_line, line, part=None):
    """The aperture's edges on one line, relative to the line's start xs; with
    `part` (i, n), those of its i-th of n subapertures, as ap_sum cuts them:
    low + (i - 1) * step to low + i * step, step = (high - low) / n."""
    s = f32(f32(ap.trace.at(line)) - f32(c1) + f32(1))
    low = f32(f32(ap.centre) + f32(ap.low))       # AP_CEN + AP_LOW, both real
    high = f32(f32(ap.centre) + f32(ap.high))
    a, b = low, high
    if part is not None:
        i, n = part
        step = f32(f32(high - low) / f32(n))
        a = f32(low + f32(f32(i - 1) * step))
        b = f32(low + f32(f32(i) * step))
    x1 = f32(max(f32(0.5), f32(a + s)) + f32(c1) - f32(xs_line))
    x2 = f32(min(f32(nc + 0.49), f32(b + s)) + f32(c1) - f32(xs_line))
    return x1, x2, low, high, s


def _line_interp(dbuf_line, nc, c1, xs_line, x2):
    """ap_asifit: the data from xs - 1 on, padded with the buffer's end
    values where it runs over, and its linear interpolant. Element k of
    `pix` (k >= 0) is image pixel xs - 1 + k."""
    xs_d = xs_line - c1 + 1
    ix2 = nint(f32(min(f32(nc + 0.49), x2))) + 1 - (xs_d - 1)
    n = ix2 + 1
    idx = np.arange(n) + (xs_d - 2)
    pix = dbuf_line[np.clip(idx, 0, nc - 1)].astype(f32)
    return pix, Interpolant("linear", pix)


def edge_weights(asi: Interpolant, x1, x2):
    """ap_edge: the fractions of the end pixels inside (x1, x2), from the
    integral of the interpolant where it is positive."""
    x1, x2 = f32(x1), f32(x2)
    ix1, ix2 = nint(x1), nint(x2)
    if ix1 == ix2:
        wt1, wt2 = f32(x2 - x1), f32(0)
    else:
        wt1, wt2 = f32(f32(ix1) - x1 + f32(0.5)), f32(x2 - f32(ix2) + f32(0.5))
    if asi(float(ix1)) > 0:
        b = f32(asi.integral(ix1 - 0.5, ix1 + 0.5))
        if b > 0:
            a = f32(asi.integral(x1, x2) if ix1 == ix2 else asi.integral(x1, ix1 + 0.5))
            if 0 < a < b:
                wt1 = f32(a / b)
    if ix1 != ix2 and asi(float(ix2)) > 0:
        b = f32(asi.integral(ix2 - 0.5, ix2 + 0.5))
        if b > 0:
            a = f32(asi.integral(ix2 - 0.5, x2))
            if 0 < a < b:
                wt2 = f32(a / b)
    return wt1, wt2


def _sum(ap, dbuf, c1, xs, sbuf, nx, nsubaps=1):
    """ap_sum: [subaperture, line], the interpolant for the edges fitted over
    the whole aperture. Every line at once: the operations of _edges, _line_interp and
    edge_weights, in their order and in single precision, so the sums are the same bits."""
    nb, nc = dbuf.shape
    row, one, half = np.arange(nb), f32(1), f32(0.5)
    start = np.asarray(xs[:nb], dtype=np.int64)
    ahead = start.astype(f32)
    s = ap.trace(np.arange(1.0, nb + 1)).astype(f32) - f32(c1) + one
    low, high = f32(f32(ap.centre) + f32(ap.low)), f32(f32(ap.centre) + f32(ap.high))
    first = start - c1 + 1                      # xs_d
    data = np.asarray(dbuf, dtype=f32)

    def rounded(v):
        v = v.astype(float)
        return np.where(v >= 0, np.floor(v + 0.5), -np.floor(-v + 0.5)).astype(np.int64)

    def limits(a, b):
        return (np.maximum(half, a + s) + f32(c1) - ahead,
                np.minimum(f32(nc + 0.49), b + s) + f32(c1) - ahead)

    whole = limits(low, high)[1] + (start - c1).astype(f32)
    n = rounded(np.minimum(f32(nc + 0.49), whole)) + 1 - (first - 1) + 1

    def pix(k):
        return data[row, np.clip(k + first - 2, 0, nc - 1)]

    def coeff(k):
        return np.where(k == n + 1, f32(2) * pix(n - 1) - pix(n - 2), pix(k - 1))

    def integral(a, b):
        na, nb_ = a.astype(np.int64), b.astype(np.int64)
        da, db = a - na.astype(f32), b - nb_.astype(f32)
        c0, c1_ = coeff(na), coeff(na + 1)
        same = (db - da) * c0 + half * (c1_ - c0) * (db * db - da * da)
        up = (one - da) * c0 + half * (c1_ - c0) * (one - da * da)
        d0, d1 = coeff(nb_), coeff(nb_ + 1)
        return np.where(na == nb_, same, up + d0 * db + half * (d1 - d0) * db * db)

    def fraction(weight, at, a, b, where):
        """The end pixel's part from the interpolant, where it is positive."""
        middle = at.astype(f32)
        total = integral(middle - half, middle + half)
        part = integral(a, b)
        there = f32(0) * coeff(at + 1) + one * coeff(at) > 0
        good = where & there & (total > 0) & (part > 0) & (part < total)
        return np.where(good, part / np.where(good, total, one), weight)

    spec = np.zeros((nsubaps, nb), dtype=f32)
    step = f32(f32(high - low) / f32(nsubaps))
    with np.errstate(all="ignore"):
        for i in range(1, nsubaps + 1):
            x1, x2 = limits(f32(low + f32(f32(i - 1) * step)), f32(low + f32(f32(i) * step)))
            ix1, ix2 = rounded(x1), rounded(x2)
            a, b = x1 + one, x2 + one
            ia, ib = rounded(a), rounded(b)
            single = ia == ib
            wt1 = np.where(single, b - a, ia.astype(f32) - a + half)
            wt2 = np.where(single, f32(0), b - ib.astype(f32) + half)
            wt1 = fraction(wt1, ia, a, np.where(single, b, ia.astype(f32) + half),
                           np.ones(nb, bool))
            wt2 = fraction(wt2, ib, ib.astype(f32) - half, b, ~single)

            def added(value, wt1=wt1, wt2=wt2, ix1=ix1, ix2=ix2):
                total = wt1 * value(ix1) + wt2 * value(ix2)
                for k in range(1, int((ix2 - ix1).max(initial=0))):
                    inside = ix1 + k < ix2
                    total = np.where(inside, total + value(ix1 + k), total)
                return total

            sums = added(pix)
            if sbuf is not None:
                sums = sums - added(
                    lambda k: sbuf[row, np.clip(k - 1, -1, sbuf.shape[1] - 1)])
            spec[i - 1] = np.where(x2 > x1, sums, f32(0))
    return spec


def _samples(text: str, centre: float):
    """ap_skyeval's reading of the sample string: a:b pairs only, relative
    to the aperture centre."""
    out = []
    for a, b in re.findall(r"(-?[\d.]+(?:[eE][-+]?\d+)?)\s*:\s*(-?[\d.]+(?:[eE][-+]?\d+)?)",
                           text):
        a, b = float(a), float(b)
        out.append((f32(centre + min(a, b)), f32(centre + max(a, b))))
        if len(out) == 20:
            break
    return out


def skyeval(ap, dbuf, c1, xs, nx, background, skybox, rdnoise, nsubaps=1):
    """ap_skyeval: the background under every pixel of the aperture
    (sbuf[line, pixel from xs]), its variance per line, and the background
    summed over each subaperture ([subaperture, line])."""
    nb, nc = dbuf.shape
    centre = f32(ap.centre)
    bx1, bx2 = ap.background_limits(10 ** 9)
    xmin = f32(centre + f32(min(ap.low, bx1)))
    xmax = f32(centre + f32(max(ap.high, bx2)))
    samples = _samples(ap.background.sample, ap.centre) or [(xmin, xmax)]
    sbuf = np.zeros((nb, nx), dtype=f32)
    svar = np.zeros(nb, dtype=f32)
    rd = f32(rdnoise)
    for iy in range(1, nb + 1):
        s = f32(ap.trace(iy))
        ix1 = max(c1, nint(f32(xmin + s)) - 1)
        ix2 = min(c1 + nc - 1, nint(f32(xmax + s)) + 1)
        nfit = ix2 - ix1 + 1
        if nfit < 3:
            continue
        data = dbuf[iy - 1, ix1 - c1:ix2 - c1 + 1]
        asi = Interpolant("linear", data) if background in ("average", "fit") else None
        avg = f32(0)
        nsky = 0
        ranges = [(f32(max(f32(ix1), f32(a + s)) - f32(ix1) + f32(1)),
                   f32(min(f32(ix2), f32(b + s)) - f32(ix1) + f32(1))) for a, b in samples]
        if background == "average":
            c = f32(0)
            for a, b in ranges:
                if b - a > 0:
                    avg = f32(avg + f32(asi.integral(a, b)))
                    c = f32(c + b - a)
                    nsky += nint(b) - nint(a) + 1
            if c > 0:
                avg = f32(avg / c)
            sbuf[iy - 1] = avg
        elif background in ("median", "minimum"):
            values = [data[j - 1] for a, b in ranges for j in range(nint(a), nint(b) + 1)]
            nsky = len(values)
            if background == "median":
                avg = _amed(values) if values else f32(0)
            else:
                avg = f32(min(values)) if values else f32(0)
            sbuf[iy - 1] = avg
        elif background == "fit":
            c = f32(centre + s)
            a = f32(f32(ix1) + c - f32(int(c)))
            xv, yv = [], []
            for _ in range(nfit - 1):
                xv.append(nint(f32(1000.0) * f32(a - c)) / 1000.0)
                yv.append(asi(float(f32(a - f32(ix1) + f32(1)))))
                a = f32(a + f32(1))
            fit = None
            try:
                fit = icfit.fit(np.array(xv), np.array(yv), ap.background,
                                xrange=ap.background_limits(10 ** 9))
            except ValueError:
                fit = None
            if fit is not None and fit.model is not None:
                lo, hi = icfit.cv_range(np.array(xv), ap.background,
                                        ap.background_limits(10 ** 9))
                positions = np.clip(xs[iy - 1] + np.arange(nx) - float(c), lo, hi)
                values = np.asarray(fit(positions), dtype=f32)
                sbuf[iy - 1] = values
                avg = f32(values.sum(dtype=np.float32) / f32(nx))
            for a, b in ranges:
                nsky += nint(b) - nint(a) + 1
        else:
            raise ValueError(f"background '{background}' is not one of none, "
                             "average, median, minimum, fit")
        if nsky > 1:
            svar[iy - 1] = max(f32(0), f32((rd + avg) / f32(nsky - 1)))

    if skybox > 1:
        _boxcar(sbuf, svar, skybox, background == "fit")

    specsky = np.zeros((nsubaps, nb), dtype=f32)
    for iy in range(1, nb + 1):
        row = sbuf[iy - 1]
        for i in range(1, nsubaps + 1):
            x1, x2, _, _, _ = _edges(ap, nc, c1, xs[iy - 1], iy, (i, nsubaps))
            if x1 >= x2:
                continue
            ix1, ix2 = nint(x1), nint(x2)
            if ix1 == ix2:
                value = f32((x2 - x1) * row[ix1 - 1])
            else:
                value = f32((f32(ix1) - x1 + f32(0.5)) * row[ix1 - 1])
                value = f32(value + (x2 - f32(ix2) + f32(0.5)) * row[ix2 - 1])
            for ix in range(ix1 + 1, ix2):
                value = f32(value + row[ix - 1])
            specsky[i - 1, iy - 1] = value
    return sbuf, svar, specsky


def _boxcar(sbuf, svar, skybox, fit):
    """ap_skyeval's running mean of skybox lines, ends held, as IRAF does
    it: the variance divided by skybox squared."""
    ny = sbuf.shape[0]

    def run(values, divisor):
        out = values.copy()
        avg = f32(0)
        for i in range(skybox):
            avg = f32(avg + values[i])
        iy = 0
        for i in range(skybox, ny):
            out[iy] = f32(avg / divisor)
            avg = f32(avg + values[i] - values[iy])
            iy += 1
        out[iy] = f32(avg / divisor)
        # shift so each mean sits at the middle of its box, ends held
        result = out.copy()
        i = ny - skybox            # 0-based index of IRAF's ny - skybox + 1
        k = ny - 1
        while k > ny - 1 - skybox // 2:
            result[k] = out[i]
            k -= 1
        while i > 0:
            result[k] = out[i]
            k -= 1
            i -= 1
        while k > 0:
            result[k] = out[0]
            k -= 1
        return result

    svar[:] = run(svar, f32(skybox ** 2))
    if fit:
        for column in range(sbuf.shape[1]):
            sbuf[:, column] = run(sbuf[:, column], f32(skybox))
    else:
        # IRAF smooths the first column and copies it across every line but
        # the first, whose other columns keep their own sky.
        level = run(sbuf[:, 0].copy(), f32(skybox))
        sbuf[1:] = level[1:, None]
        sbuf[0, 0] = level[0]


# ------------------------------------------------------- variance weighting

def _profile(ap, dbuf, c1, xs, sbuf, svar, nx, rdnoise, saturation, clean, lsigma,
             usigma, niterate, log, polysep=0.9, polyorder=10):
    """ap_profile: the normalised profile, profile[line, ix] -- by ap_horne when the
    aperture starts at one pixel on every line, by ap_marsh when it moves (fit2d)."""
    nb, nc = dbuf.shape
    rd2 = square(rdnoise)
    sat = None if saturation is None else f32(saturation)
    vmin = f32(1) if rd2 == 0 else rd2
    iters = niterate if clean else 0
    profile = np.zeros((nb, nx), dtype=f32)
    spec = np.zeros(nb, dtype=f32)
    x1s = np.zeros(nb, dtype=f32)
    x2s = np.zeros(nb, dtype=f32)
    reject = np.zeros((nb, nx + 2), dtype=bool)      # True = usable, 1-based ix
    pixes = []
    nrej = 0
    for iy in range(1, nb + 1):
        x1, x2, _, _, _ = _edges(ap, nc, c1, xs[iy - 1], iy)
        x1s[iy - 1], x2s[iy - 1] = x1, x2
        ix1, ix2 = nint(x1), nint(x2)
        reject[iy - 1, max(1, ix1):min(nx, ix2) + 1] = True
        if x1 >= x2:
            pixes.append(None)
            continue
        pix, asi = _line_interp(dbuf[iy - 1], nc, c1, xs[iy - 1], x2 + f32(xs[iy - 1] - c1))
        pixes.append((pix, asi))
        sky = sbuf[iy - 1] if sbuf is not None else np.zeros(nx, dtype=f32)
        wt1, wt2 = edge_weights(asi, x1 + 1, x2 + 1)
        s = f32(0)
        for ix in range(ix1, ix2 + 1):
            if sat is not None and pix[ix] > sat:
                s = f32(0)
                nrej += 1
                break
            d = f32(pix[ix] - sky[ix - 1])
            if ix1 == ix2 or ix == ix1:
                d = f32(wt1 * d)
            elif ix == ix2:
                d = f32(wt2 * d)
            s = f32(s + d)
        if s > 0:
            for ix in range(ix1, ix2 + 1):
                profile[iy - 1, ix - 1] = max(f32(0), f32((pix[ix] - sky[ix - 1]) / s))
        spec[iy - 1] = s
    if nrej == nb:
        raise ValueError("All profiles contain saturated pixels")
    if nrej:
        log.append(f"EXTRACT: {nrej} profiles with saturated pixels in aperture {ap.number}")

    tfac = f32(2)
    nreject = 0
    for i in range(iters + 1):
        if int(np.min(xs)) == int(np.max(xs)):
            _horne(ap, dbuf, c1, xs, spec, sbuf, svar, reject, profile, nx, rd2, vmin, x1s)
        else:
            _marsh(dbuf, c1, xs, spec, sbuf, svar, reject, profile, nx, rd2, vmin, x1s, x2s,
                   polysep, polyorder)
        if i == iters:
            break
        chisq = f32(0)
        nsum = 0
        rrej = f32(0)
        dat = f32(0)
        ixrej = iyrej = 0
        nrej = 0
        for iy in range(1, nb + 1):
            s = spec[iy - 1]
            if s <= 0 or pixes[iy - 1] is None:
                continue
            pix, asi = pixes[iy - 1]
            sky = sbuf[iy - 1] if sbuf is not None else np.zeros(nx, dtype=f32)
            var0 = f32(rd2 + svar[iy - 1]) if sbuf is not None else rd2
            wt1, wt2 = edge_weights(asi, x1s[iy - 1] + 1, x2s[iy - 1] + 1)
            ix1, ix2 = nint(x1s[iy - 1]), nint(x2s[iy - 1])
            for ix in range(ix1, ix2 + 1):
                if not reject[iy - 1, ix]:
                    continue
                nsum += 1
                predict = max(f32(0), f32(s * profile[iy - 1, ix - 1] + sky[ix - 1]))
                var = max(vmin, f32(var0 + predict))
                resid = f32((pix[ix] - predict) / np.sqrt(var, dtype=f32))
                chisq = f32(chisq + resid * resid)
                p = wt1 if (ix1 == ix2 or ix == ix1) else (wt2 if ix == ix2 else f32(1))
                if resid < -tfac * lsigma or resid > tfac * usigma:
                    spec[iy - 1] = f32(spec[iy - 1] - p * (pix[ix] - predict))
                    nrej += 1
                    reject[iy - 1, ix] = False
                elif abs(resid) > abs(rrej):
                    rrej = resid
                    dat = f32(p * (pix[ix] - predict))
                    ixrej, iyrej = ix, iy
        if nsum == 0:
            raise ValueError("All pixels rejected")
        tfac = f32(np.sqrt(chisq / f32(nsum)))
        if rrej < -tfac * lsigma or rrej > tfac * usigma:
            spec[iyrej - 1] = f32(spec[iyrej - 1] - dat)
            reject[iyrej - 1, ixrej] = False
            nrej += 1
        nreject += nrej
        if nrej == 0:
            break
    if clean:
        log.append(f"EXTRACT: {nreject} pixels rejected for profile from aperture "
                   f"{ap.number}")
    return profile


def _horne(ap, dbuf, c1, xs, spec, sbuf, svar, reject, profile, nx, rd2, vmin, x1s):
    """ap_horne: each column of the profile, divided by the spectrum
    estimate, fitted along the dispersion by a weighted cubic spline of
    2 (tilt + trace order) pieces."""
    nb = dbuf.shape[0]
    p, s = float(x1s.min()), float(x1s.max())
    ncoeff = 1
    fit = ap.trace.fit
    if fit is not None and fit.model is not None:
        ncoeff = _ncoeff(fit)
    order = 2 * (int(f32(s - p + 1)) + max(0, ncoeff - 2))
    lines = np.arange(1, nb + 1, dtype=float)
    spline = icfit.FitSpec(function="spline3", order=order, niterate=0)
    for ix in range(1, nx + 1):
        w = np.zeros(nb, dtype=f32)
        values = profile[:, ix - 1].copy()
        wmin = MAX_REAL
        for iy in range(1, nb + 1):
            sp = spec[iy - 1]
            if sp > 0 and reject[iy - 1, ix]:
                sk = sbuf[iy - 1, ix - 1] if sbuf is not None else f32(0)
                var0 = f32(rd2 + svar[iy - 1]) if sbuf is not None else rd2
                expected = f32(sp * profile[iy - 1, ix - 1] + sk)
                var = max(vmin, f32(var0 + max(f32(0), expected)))
                var = f32(square(sp) / var)
                wmin = min(wmin, float(var))
                w[iy - 1] = var
                col = xs[iy - 1] - 1 + ix          # image pixel
                values[iy - 1] = f32((dbuf[iy - 1, col - c1] - sk) / sp)
            else:
                w[iy - 1] = 0
        if wmin == MAX_REAL:
            w[:] = 1
        else:
            w = np.maximum(w, f32(wmin / 10.0))
        model = icfit._build(lines, values.astype(float), spline, w.astype(float),
                             xrange=(1.0, float(nb)))
        profile[:, ix - 1] = np.maximum(np.asarray(model(lines), dtype=f32), f32(0))


def _pow(base, exponent: int) -> float:
    """f2c's pow_ri: a real to an integer power, by squaring, in double."""
    result, x, n = 1.0, float(base), exponent
    while n:
        if n & 1:
            result *= x
        n >>= 1
        if n:
            x *= x
    return result


def _marsh(dbuf, c1, xs, spec, sbuf, svar, reject, profile, nx, rd2, vmin, x1s, x2s,
           polysep=0.9, polyorder=10):
    """ap_marsh (Marsh 1989): the profile of a tilted spectrum as overlapping
    triangles `polysep` pixels apart across the aperture, each scaled by a
    polynomial of `polyorder` terms along the dispersion, fitted by weighted least
    squares to the data over the spectrum estimate; then made positive."""
    from .llsq import hfti

    nb = dbuf.shape[0]
    npols = int(f32(f32(x2s[0] - x1s[0]) + f32(2)) / f32(polysep))
    spix = f32(f32(f32(x2s[0] - x1s[0]) + f32(2)) / f32(npols))
    order = int(polyorder)
    nside = npols * order
    if spix > 1:
        raise ValueError("Polynomial separation too large")
    work = np.zeros(nside * nside + 1, dtype=f32)     # 1-based, as approfile.x's
    work1 = np.zeros(nside + 1, dtype=f32)
    ysum = np.zeros(nb + 1, dtype=f32)
    zeros = np.zeros(nx, dtype=f32)
    dx0 = f32(f32(0.5) - spix)
    dx1 = abs(dx0)
    dx2 = f32(f32(1) - square(f32(dx0 / spix)))
    dx3 = f32(f32(0.5) + spix)
    dx4 = f32(f32(np.sqrt(2.0)) * spix)

    def q(xz):
        xt = abs(xz)
        if xt >= dx1:
            if xt >= 0.5:
                return square(f32((xt - dx3) / dx4))
            return f32(f32(1) - square(f32((xt - dx0) / dx4)))
        if xt <= dx0:
            return f32(1)
        return f32(dx2 - square(f32(xz / spix)))

    def line(iy):
        sky = sbuf[iy - 1] if sbuf is not None else zeros
        var0 = f32(rd2 + svar[iy - 1]) if sbuf is not None else rd2
        start = xs[iy - 1] - c1 - 1             # data[ix] is dbuf[iy - 1, start + ix]
        return sky, var0, start

    powers = [[_pow(f32(f32(iy) / f32(nb)), ip) for ip in range(2 * order)]
              for iy in range(nb + 1)]

    for jl in range(npols):
        for iy in range(1, nb + 1):
            s = spec[iy - 1]
            if s <= 0:
                continue
            xj = f32(f32(x1s[iy - 1] - f32(1)) + f32(spix * f32(f32(jl) + f32(0.5))))
            ix1, ix2 = nint(f32(xj - spix)), nint(f32(xj + spix))
            if ix1 < 1 or ix2 > nx:
                ysum[iy] = 0
                continue
            sky, var0, start = line(iy)
            total = 0.0
            for ix in range(ix1, ix2 + 1):
                if not reject[iy - 1, ix]:
                    continue
                p = profile[iy - 1, ix - 1]
                sk = sky[ix - 1]
                dat = f32(dbuf[iy - 1, start + ix] - sk)
                var = max(vmin, f32(var0 + max(f32(0), f32(s * p + sk))))
                total += float(f32(f32(f32(q(f32(xj - f32(ix))) * s) * dat) / var))
            ysum[iy] = total
        index1 = order * jl
        for il in range(1, order + 1):
            total = 0.0
            for iy in range(1, nb + 1):
                if spec[iy - 1] > 0:
                    total += float(ysum[iy]) * powers[iy][il - 1]
            work1[index1 + il] = total

    ip1 = nside - 1
    ip2 = order * ip1
    for jl in range(npols):
        for kl in range(jl + 1):
            if spix * f32(jl - kl - 2) > 0:
                continue
            for iy in range(1, nb + 1):
                s = spec[iy - 1]
                if s <= 0:
                    continue
                sky, var0, _ = line(iy)
                xj = f32(f32(x1s[iy - 1] - f32(1)) + f32(spix * f32(f32(jl) + f32(0.5))))
                xk = f32(f32(x1s[iy - 1] - f32(1)) + f32(spix * f32(f32(kl) + f32(0.5))))
                ix1, ix2 = nint(f32(xj - spix)), nint(f32(xk + spix))
                if ix2 < ix1 or ix1 < 1 or ix2 > nx:
                    ysum[iy] = 0
                    continue
                s2 = f32(s * s)
                total = 0.0
                for ix in range(ix1, ix2 + 1):
                    if not reject[iy - 1, ix]:
                        continue
                    p = profile[iy - 1, ix - 1]
                    sk = sky[ix - 1]
                    var = max(vmin, f32(var0 + max(f32(0), f32(s * p + sk))))
                    qj = q(f32(xj - f32(ix)))
                    qk = q(f32(xk - f32(ix))) if kl != jl else qj
                    total += float(f32(f32(f32(qj * qk) * s2) / var))
                ysum[iy] = total
            for il in range(1, order + 1):
                for ll in range(1, il + 1):
                    total = 0.0
                    ip = il + ll - 2
                    for iy in range(1, nb + 1):
                        if spec[iy - 1] > 0:
                            total += float(ysum[iy]) * powers[iy][ip]
                    value = f32(total)
                    index1 = nside * (order * jl + il - 1) + order * kl + ll
                    work[index1] = value
                    if ll != il:
                        ip = ip1 * (ll - il)
                        index2 = index1 + ip
                        work[index2] = value
                    else:
                        index2 = index1
                    if kl != jl:
                        index3 = index2 + ip2 * (kl - jl)
                        work[index3] = value
                        if ll != il:
                            work[index3 - ip] = value

    x = work1[1:].copy()
    hfti(work[1:].copy(), nside, nside, nside, x, 1, 1, 0.01)
    coeff = np.zeros(nside + 1, dtype=f32)              # [npols * (jl - 1) + il]
    for jl in range(1, order + 1):
        for il in range(1, npols + 1):
            coeff[npols * (jl - 1) + il] = x[order * (il - 1) + jl - 1]

    for iy in range(1, nb + 1):
        xadd = f32(x1s[iy - 1] - f32(1))
        for ix in range(1, nx + 1):
            xj = f32(f32(f32(ix) - xadd) - f32(0.5))
            xk = f32(f32(f32(ix) - xadd) + f32(0.5))
            first = max(1, min(int(f32(f32(xj / spix) + f32(0.5))), npols))
            last = max(1, min(int(f32(f32(xk / spix) + f32(1.5))), npols))
            total = 0.0
            for jl in range(order):
                index1 = npols * jl
                part = 0.0
                for il in range(first, last + 1):
                    xz = f32(f32(xadd + f32(spix * f32(f32(il - 1) + f32(0.5)))) - f32(ix))
                    part += float(f32(q(xz) * coeff[index1 + il]))
                total += part * powers[iy][jl]
            profile[iy - 1, ix - 1] = f32(max(0.0, total))


def _ncoeff(fit) -> int:
    """CVNCOEFF of the trace fit: terms for a polynomial, pieces + 3 for a
    cubic spline, pieces + 1 for a linear one."""
    function, order = fit.spec.function, int(fit.spec.order)
    if function == "spline3":
        return order + 3
    if function == "spline1":
        return order + 1
    return order


def _variance(ap, dbuf, c1, xs, sbuf, svar, profile, nx, rdnoise, saturation, clean,
              lsigma, usigma, nclean, log, record=None, nsubaps=1):
    """ap_variance: the variance-weighted spectrum, the raw one and sigma, each
    [subaperture, line]. `record`, a list per subaperture, gets each line's
    final weights -- (line, pixels, weights normalised as the spectrum is) --
    for the error the image's own variance gives (section 12). A subaperture
    takes the weights of the whole aperture's profile over its own pixels,
    divided by the whole aperture's sum of weights, as IRAF does."""
    nb, nc = dbuf.shape
    rd2 = square(rdnoise)
    sat = None if saturation is None else f32(saturation)
    vmin = f32(1) if rd2 == 0 else rd2
    if clean:
        niter = max(1, int(nclean * nx)) if nclean < 1 else max(1, int(min(nx, nclean)))
    else:
        niter = 0
    spec = np.zeros((nsubaps, nb), dtype=f32)
    raw = np.zeros((nsubaps, nb), dtype=f32)
    sigma = np.full((nsubaps, nb), -1, dtype=f32)
    whole_spec, whole_raw, whole_sigma = spec[0], raw[0], sigma[0]
    nreject = 0
    total1 = total2 = f32(0)
    for iy in range(1, nb + 1):
        x1, x2, _, _, _ = _edges(ap, nc, c1, xs[iy - 1], iy)
        if x1 >= x2:
            continue
        ix1, ix2 = nint(x1), nint(x2)
        pix, asi = _line_interp(dbuf[iy - 1], nc, c1, xs[iy - 1], x2 + f32(xs[iy - 1] - c1))
        sky = sbuf[iy - 1] if sbuf is not None else np.zeros(nx, dtype=f32)
        var0 = f32(rd2 + svar[iy - 1]) if sbuf is not None else rd2
        wt1, wt2 = edge_weights(asi, x1 + 1, x2 + 1)
        prof = profile[iy - 1]
        span = range(ix1, ix2 + 1)
        wt = {}
        data1 = {}
        yplot = {}
        eplot = {}
        fplot = {}
        saturated = False
        total = sw = swv = f32(0)
        for ix in span:
            w = wt1 if (ix1 == ix2 or ix == ix1) else (wt2 if ix == ix2 else f32(1))
            dat = pix[ix]
            if sat is not None and dat > sat:
                saturated = True
            sk = sky[ix - 1]
            whole_raw[iy - 1] = f32(whole_raw[iy - 1] + w * (dat - sk))
            data1[ix] = f32(dat - sk)
            yplot[ix] = data1[ix]
            wt[ix] = w
            var = max(vmin, f32(var0 + max(f32(0), dat)))
            w = f32(prof[ix - 1] / var)
            var = f32(np.sqrt(var, dtype=f32))
            eplot[ix] = var
            total = f32(total + w * (dat - sk))
            sw = f32(sw + w * prof[ix - 1])
            swv = f32(swv + square(w * var))
        if sw > 0:
            whole_spec[iy - 1] = f32(total / sw)
            whole_sigma[iy - 1] = f32(np.sqrt(swv, dtype=f32) / abs(sw))
        else:
            whole_spec[iy - 1], whole_sigma[iy - 1] = f32(0), f32(-1)

        total = sw = swv = sum1 = sum2 = f32(0)
        for ix in span:
            sum1 = f32(sum1 + wt[ix] * data1[ix])
            if eplot[ix] <= 0:
                continue
            sk = sky[ix - 1]
            s = f32(max(f32(0), whole_spec[iy - 1]) * prof[ix - 1])
            var = max(vmin, f32(var0 + f32(s + sk)))
            w = f32(prof[ix - 1] / var)
            var = f32(np.sqrt(var, dtype=f32))
            eplot[ix] = var
            fplot[ix] = s
            total = f32(total + w * data1[ix])
            sw = f32(sw + w * prof[ix - 1])
            swv = f32(swv + square(w * var))
        if sw > 0:
            whole_spec[iy - 1] = f32(total / sw)
            whole_sigma[iy - 1] = f32(np.sqrt(swv, dtype=f32) / abs(sw))
            sum2 = f32(sum2 + whole_spec[iy - 1])
        else:
            whole_spec[iy - 1], whole_sigma[iy - 1] = f32(0), f32(-1)
            sum1 = sum2 = f32(0)

        nrej = 0
        for _ in range(niter):
            irej, rrej = 0, f32(0)
            for ix in span:
                if eplot[ix] <= 0:
                    continue
                s = f32(max(f32(0), whole_spec[iy - 1]) * prof[ix - 1])
                sk = sky[ix - 1]
                var = f32(np.sqrt(max(vmin, f32(var0 + max(f32(0), f32(s + sk)))), dtype=f32))
                fplot[ix] = s
                eplot[ix] = var
                resid = f32((data1[ix] - fplot[ix]) / var)
                if abs(resid) > abs(rrej):
                    rrej, irej = resid, ix
            if rrej <= -lsigma or rrej >= usigma:
                eplot[irej] = -eplot[irej]
                data1[irej] = fplot[irej]
                nrej += 1
            else:
                break
            total = sw = swv = sum1 = sum2 = f32(0)
            for ix in span:
                sum1 = f32(sum1 + wt[ix] * data1[ix])
                if eplot[ix] <= 0:
                    continue
                w = f32(prof[ix - 1] / square(eplot[ix]))
                total = f32(total + w * data1[ix])
                sw = f32(sw + w * prof[ix - 1])
                swv = f32(swv + square(w * eplot[ix]))
            if sw > 0:
                whole_spec[iy - 1] = f32(total / sw)
                whole_sigma[iy - 1] = f32(np.sqrt(swv, dtype=f32) / abs(sw))
                sum2 = f32(sum2 + whole_spec[iy - 1])
            else:
                whole_spec[iy - 1], whole_sigma[iy - 1] = f32(0), f32(-1)
                sum1 = sum2 = f32(0)
        nreject += nrej
        total1 = f32(total1 + sum1)
        total2 = f32(total2 + sum2)
        if record is not None and nsubaps == 1:
            kept = [ix for ix in span if eplot[ix] > 0]
            w = np.array([float(prof[ix - 1]) / float(eplot[ix]) ** 2 for ix in kept])
            norm = float(np.sum(w * np.array([float(prof[ix - 1]) for ix in kept])))
            record[0].append((iy, kept, w / norm if norm > 0 else np.zeros_like(w)))
        if nsubaps > 1:
            for i in range(1, nsubaps + 1):
                x1, x2, _, _, _ = _edges(ap, nc, c1, xs[iy - 1], iy, (i, nsubaps))
                if x1 >= x2:
                    spec[i - 1, iy - 1] = raw[i - 1, iy - 1] = f32(0)
                    sigma[i - 1, iy - 1] = f32(-1)
                    continue
                ix1, ix2 = nint(x1), nint(x2)
                wt1, wt2 = edge_weights(asi, x1 + 1, x2 + 1)
                total = swv = f32(0)
                raw[i - 1, iy - 1] = f32(0)
                kept = []
                for ix in range(ix1, ix2 + 1):
                    w = wt1 if (ix1 == ix2 or ix == ix1) else (wt2 if ix == ix2 else f32(1))
                    raw[i - 1, iy - 1] = f32(raw[i - 1, iy - 1] + w * yplot.get(ix, f32(0)))
                    if eplot.get(ix, f32(0)) <= 0:
                        continue
                    w = f32(prof[ix - 1] / square(eplot[ix]))
                    total = f32(total + w * data1[ix])
                    swv = f32(swv + square(w * eplot[ix]))
                    kept.append(ix)
                if sw > 0:
                    spec[i - 1, iy - 1] = f32(total / sw)
                    sigma[i - 1, iy - 1] = f32(np.sqrt(swv, dtype=f32) / abs(sw))
                else:
                    spec[i - 1, iy - 1], sigma[i - 1, iy - 1] = f32(0), f32(-1)
                if record is not None:
                    w = np.array([float(prof[ix - 1]) / float(eplot[ix]) ** 2 for ix in kept])
                    record[i - 1].append((iy, kept, w / float(sw) if sw > 0
                                          else np.zeros_like(w)))
        if saturated:
            sigma[:, iy - 1] = -sigma[:, iy - 1]

    if total1 * total2 <= 0:
        log.append(f"EXTRACT: WARNING - Aperture {ap.number}: total variance weighted "
                   f"flux {float(total2):g}, unweighted {float(total1):g}; bias factor "
                   "ignored")
    else:
        factor = f32(total1 / total2)
        spec = (spec * factor).astype(f32)
        sigma = (sigma * factor).astype(f32)
        log.append(f"EXTRACT: Aperture {ap.number} variance spectrum bias factor is "
                   f"{float(factor):g}")
    if clean:
        log.append(f"EXTRACT: {nreject} pixels rejected from aperture {ap.number}")
    return spec, raw, sigma
