"""The IIDS's and the IRS's spectra: one to a file, root.0001, root.0002...

What noao/onedspec/irsiids does to them that is arithmetic: the coincidence corrections, the
division by a flat, the fit to one, and the beam switching. Operation for operation in single
precision, as IRAF's is; what the header is told is the task's (tasks/iids.py).

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import advice, curfit, iraffmt, odrecords

f32, f64 = np.float32, np.float64
EXPOSURES = ("EXPOSURE", "ITIME", "EXPTIME")
MAX_BEAMS = 100


# ------------------------------------------------------------- the names

def in_order(records: str) -> list[int]:
    """get_next_entry: the numbers in the order they are given, a range forwards."""
    ranges, count = odrecords.decode_ranges(records)
    if count > odrecords.MAXRECS:
        advice.fail("Too many records", f"give at most {odrecords.MAXRECS} record numbers.")
    out = []
    for first, last, step in ranges:
        if step == 0:
            advice.fail("Bad range specification", "a step (the number after x) has to be 1 "
                                                   "or more.")
        out.extend(range(min(first, last), max(first, last) + 1, step))
    return out


def names(roots: str, records: str) -> list[str]:
    """get_next_image: the first root with each number, or the template itself when no
    numbers are given."""
    from . import images

    listed = [name for token in images.split_list(roots) for name, _ in images.named(token)]
    if not records.strip():
        return listed
    root = listed[0].removesuffix(".fits")
    return [f"{root}.{number:04d}" for number in in_order(records)]


def file_of(name: str) -> Path:
    """The file of a record: root.0001 is root.0001.fits."""
    path = Path(name)
    return path if path.is_file() or name.endswith(".fits") else Path(name + ".fits")


# ----------------------------------------------------------- one spectrum

@dataclass
class Record:
    """One file: its pixels in single precision, a line or more, and its header."""

    name: str
    path: Path
    data: np.ndarray                #: (lines, pixels)
    header: Any
    var: np.ndarray | None = None
    dq: np.ndarray | None = None
    apertures: list | None = None   #: when it is a table of harwood's

    @property
    def title(self) -> str:
        return str(self.header.get("OBJECT", "")).strip()

    @property
    def y(self) -> np.ndarray:
        return self.data[0]

    def flag(self, key: str, default: int = -1) -> int:
        """imgeti: a flag, or -1 without it."""
        value = real(self.header, key)
        return default if value is None else int(value)

    @property
    def beam(self) -> int:
        return self.flag("BEAM-NUM", 0)

    @property
    def is_object(self) -> bool:
        return self.flag("OFLAG", 1) == 1

    @property
    def exposure(self) -> f32:
        """EXPOSURE, or ITIME, or EXPTIME, or 1."""
        for key in EXPOSURES:
            value = real(self.header, key)
            if value is not None:
                return f32(value)
        return f32(1)

    def shdr(self):
        """What shdr_open says of it: the dispersion, the flags."""
        from . import shdr

        if self.apertures is not None:
            smw, data = shdr.from_harwood(self.path, self.header)
        else:
            shape = self.data.shape if self.data.shape[0] > 1 else self.data.shape[1:]
            smw, data = shdr.open_smw(self.header, tuple(reversed(shape))), None
        return shdr.shdr_open(smw, data, self.name, 1, 1, None)


def real(header, key: str) -> float | None:
    """imgetr: a keyword's number, sexagesimal too; None without it or for INDEF."""
    value = header.get(key)
    if value is None or isinstance(value, bool):
        return None
    number = iraffmt.ctod(str(value))
    return None if number is None or abs(number) >= iraffmt.INDEF else float(number)


def read(name: str) -> Record:
    """immap: OSError when it is not there or is not an image."""
    from . import mef, spectrum

    path = file_of(name)
    if not path.is_file():
        raise FileNotFoundError(f"Cannot open image ({name})")
    if spectrum.count(path):
        from astropy.io import fits

        apertures = spectrum.read(path)
        header = fits.getheader(path)
        length = max(len(a.flux) for a in apertures)
        data = np.zeros((len(apertures), length), f32)
        for line, aperture in enumerate(apertures):
            data[line, :len(aperture.flux)] = aperture.flux
        first = apertures[0]
        var = None if first.error is None else np.asarray(first.error, float)[None] ** 2
        bad = None if first.dq is None else np.asarray(first.dq)[None]
        return Record(name, path, data, header, var, bad, apertures)
    data, header, var, bad = mef.load(str(path))
    if data.ndim > 2:
        data = data.reshape((-1, data.shape[-1]))
        var = None if var is None else var.reshape(data.shape)
        bad = None if bad is None else np.asarray(bad).reshape(data.shape)
    return Record(name, path, np.atleast_2d(np.asarray(data, f32)), header,
                  None if var is None else np.atleast_2d(var),
                  np.atleast_2d(bad) if bad is not None and np.any(bad) else None)


def set_exposure(header, value, key: str) -> None:
    """The exposure the pixels have now, under `key` and under whichever of the other two
    names is there: one left as it was would be read before it by the next task."""
    for name in EXPOSURES:
        if name == key or name in header:
            header[name] = float(f32(value))


# ----------------------------------------------- the coincidence corrections

def coincor(x, expo, coflag: int, deadtime, power, mode: str) -> tuple[np.ndarray, int]:
    """coincor.x: the counts as they would have been, and the CO-FLAG they have now."""
    x = np.asarray(x, f32)
    expo, dt, power = f32(expo), f32(deadtime), f32(power)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if mode == "photo":
            return (x * np.exp((x * dt / expo).astype(f64))).astype(f32), 2
        out = x.copy()
        if coflag == -1:
            left = f32(1) - x / expo * dt
            good = (left > 0) & (left <= 1)
            out[good] = (-expo * np.log(left[good].astype(f64)) / f64(dt)).astype(f32)
            coflag = 0
        if coflag == 0 and power != 1:
            good = out > 0
            out[good] = (f64(expo) * (out[good] / expo).astype(f64) ** f64(power)).astype(f32)
            coflag = 1
    return out, coflag


def coincor_slope(x, expo, coflag: int, deadtime, power, mode: str) -> np.ndarray:
    """How fast the corrected counts grow with the counts, for the variance."""
    x, step = np.asarray(x, f64), 1e-3
    dx = np.maximum(np.abs(x) * step, step)
    high, low = (np.asarray(_double(x + s * dx, expo, coflag, deadtime, power, mode))
                 for s in (1, -1))
    return (high - low) / (2 * dx)


def _double(x, expo, coflag, dt, power, mode):
    expo, dt, power = float(expo), float(dt), float(power)
    if mode == "photo":
        return x * np.exp(x * dt / expo)
    out = x.copy()
    if coflag == -1:
        left = 1 - x / expo * dt
        good = (left > 0) & (left <= 1)
        out[good] = -expo * np.log(left[good]) / dt
        coflag = 0
    if coflag == 0 and power != 1:
        good = out > 0
        out[good] = expo * (out[good] / expo) ** power
    return out


# ------------------------------------------------------------- the flat's fit

@dataclass
class FlatFit:
    """t_flatfit's fit to one aperture's sum: linefit, and what it is drawn with."""

    y: np.ndarray
    function: str
    order: int
    lower: float
    upper: float
    ngrow: int
    curve: curfit.Curve | None = None
    first: bool = True
    weights: np.ndarray = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.y = np.asarray(self.y, f32)
        self.x = np.arange(1, self.y.size + 1, dtype=f32)

    def iterate(self) -> int:
        """linefit: the fit if there is none yet, and one round of rejection."""
        if self.first:
            self.weights = np.ones(self.y.size, f32)
            self.curve = curfit.Curve(self.function, self.order, 1.0, float(self.y.size))
            self.curve.accumulate(self.x, self.y, self.weights)
            self._solve()
            self.first = False
        if self.lower > 0 or self.upper > 0:
            return self._reject()
        return 0

    def _solve(self) -> None:
        if self.curve.solve() == curfit.NO_DEG_FREEDOM:
            advice.fail("Cannot fit data -- too many points rejected",
                        "raise --lower and --upper, or lower --order, --ngrow or --niter.")

    def _reject(self) -> int:
        at = self.values()
        used = self.weights != 0
        residual = self.y - at
        n = int(used.sum())
        if n < 2:
            advice.fail("Cannot fit data -- too many points rejected",
                        "raise --lower and --upper, or lower --order, --ngrow or --niter.")
        square = residual[used] * residual[used]
        sigma = f32(math.sqrt(f32(np.add.accumulate(square, dtype=f32)[-1] / f32(n - 1))))
        low, high = f32(-f32(self.lower) * sigma), f32(f32(self.upper) * sigma)
        npoints, rejected, i = self.y.size, 0, 0
        while i < npoints:
            if self.weights[i] != 0 and (residual[i] < low or residual[i] > high):
                last = min(npoints - 1, i + self.ngrow)
                for j in range(max(0, i - self.ngrow), last + 1):
                    if self.weights[j] != 0:
                        self.curve.reject(self.x[j], self.y[j], self.weights[j])
                        self.weights[j] = 0
                        rejected += 1
                i = last
            i += 1
        if rejected:
            self._solve()
        return rejected

    def values(self) -> np.ndarray:
        """cveval at each pixel."""
        return np.array([self.curve(x) for x in self.x], f32)

    def errors(self) -> np.ndarray:
        """plot_fit_er: what the fit leaves, as a fraction of the data."""
        fitted = self.curve.vector_at(self.x)
        out = np.zeros(self.y.size, f32)
        some = self.y != 0
        out[some] = (self.y[some] - fitted[some]) / self.y[some]
        return out

    def status(self, errors: bool = False) -> str:
        """show_status, with get_sigma or get_sigma0."""
        used = self.weights != 0
        left = self.errors() if errors else self.y - self.curve.vector_at(self.x)
        square = left[used] * left[used]
        n = int(used.sum())
        total = np.add.accumulate(square, dtype=f32)[-1]
        rms = math.sqrt(f32(total / f32(n - 1))) if n > 1 else 0.0
        return (f"Fit type: {self.function.capitalize()}    order: {self.order:2d}    "
                f"rms: {iraffmt.printf(float(f32(rms)), 'f', 3, 6):>6}   "
                f"points: {n} out of {self.y.size}")

    def normalized(self, div_min: float) -> np.ndarray:
        """The sum over its fit, div_min in place of a fit that is zero."""
        at = self.values()
        at[at == 0] = max(f32(0), f32(div_min))
        if (at == 0).any():
            advice.fail("the fit is zero at some pixels, and --div-min is not above zero",
                        "give a --div-min above zero, 1 for one.")
        return self.y / at


# ------------------------------------------------------------- beam switching

def counts_in(y, wave1, wave2, w0, wpc) -> f32:
    """sum_spec: the counts of the pixels wholly between two wavelengths, never under 0."""
    w0, wpc = f32(w0), f32(wpc)

    def index(w):
        return f32(f32(f32(w) - w0) / wpc + f32(1))

    first = max(int(f32(index(wave1) + f32(1))), 1)
    last = min(max(int(index(wave2)), first), len(y))
    if last < first:
        return f32(0)
    total = np.add.accumulate(np.asarray(y[first - 1:last], f32), dtype=f32)[-1]
    return max(f32(total), f32(0))


class Extinction:
    """de_ext_spec's table: the magnitudes per airmass at each pixel, once for a grid."""

    def __init__(self, curve) -> None:
        self.curve, self.known = curve, {}

    def at(self, w0, wpc, n: int) -> np.ndarray:
        from . import flux

        key = (float(w0), float(wpc), n)
        if key not in self.known:
            wave = f32(w0) + np.arange(n, dtype=f32) * f32(wpc)
            self.known[key] = np.asarray(flux.extinction_at(wave, self.curve), f32)
        return self.known[key]

    def factor(self, airmass, w0, wpc, n: int) -> np.ndarray:
        """What the pixels are multiplied by, in double: 10 ** (0.4 airmass k)."""
        return 10.0 ** (f32(f32(0.4) * f32(airmass)) * self.at(w0, wpc, n)).astype(f64)


@dataclass
class Observation:
    """One spectrum as bswitch takes it in."""

    record: Record
    sh: Any
    airmass: float | None
    extinct: bool               #: its extinction is still to be taken off

    @property
    def beam(self) -> int:
        return self.sh.beam

    @property
    def rate(self) -> tuple[np.ndarray, np.ndarray | None]:
        time = f32(self.sh.it)
        var = self.record.var
        return self.record.y / time, None if var is None else var[0] / float(time) ** 2


@dataclass
class Side:
    """One aperture's objects or its skies, until they are written."""

    total: np.ndarray | None = None
    var: np.ndarray | None = None
    dq: np.ndarray | None = None
    counts: list = field(default_factory=list)
    names: list = field(default_factory=list)
    exposure: f32 = f32(0)
    last: Observation | None = None
    n: int = 0

    def add(self, y, var, dq, weight) -> None:
        if self.total is None:
            self.total = np.zeros(y.size, f32)
            self.var = np.zeros(y.size) if var is not None else None
        size = min(self.total.size, y.size)
        self.total = (y[:size] * f32(weight)) + self.total[:size]
        self.var = None if self.var is None or var is None else \
            self.var[:size] + var[:size] * float(weight) ** 2
        if dq is not None:
            self.dq = dq[:size] if self.dq is None else self.dq[:size] | dq[:size]
        elif self.dq is not None:
            self.dq = self.dq[:size]

    def normalize(self, weighted: bool, scale=1) -> None:
        """accum_norm: a mean rate, times the exposure all together."""
        weights = np.add.accumulate(np.asarray(self.counts, f32), dtype=f32)[-1] \
            if weighted and self.counts else f32(self.n)
        factor = f32(self.exposure / (weights if weights != 0 else f32(1)))
        self.total = self.total * factor
        if scale != 1:
            self.total = self.total * f32(scale)
        if self.var is not None:
            self.var = self.var * (float(factor) * float(scale)) ** 2
