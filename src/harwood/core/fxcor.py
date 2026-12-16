"""IRAF's fxcor (noao.rv), in batch: Fourier cross-correlation radial velocities.

From iraf-community 2.18, noao/rv: t_fxcor.x (rv_clpars, rv_mask_regions, rv_imio),
rvbatch.x (rv_batch, rv_batch_xcor, rv_gwindow), rvgetim.x, readtlist.x,
rvdatacheck.x, rvrebin.x, contin.x, rvfftcorr.x, prepspec.x, rvcorrel.x,
numrep.x, fftutil.x, rvfilter.x, rvfitfunc.x, rvfgauss.x, rvfparab.x, rvfuncs.x,
rvrvcor.x, rvutil.x, rvimutil.x, aplists.x, rvsample.x, rvwrite.x, rvwparam.x,
rvvfit.x, rverrmsg.x and rvstrings.x.

What IRAF does, in its order: each spectrum on a log-wavelength axis (a linear one
resampled by shdr_linear with rv.interp), the object or the template rebinned
onto the other's step, the continuum fitted (ICFIT, in real) and subtracted, the
two placed on the global grid, apodized by a cosine bell, centred in a power of
two and normalized, their transforms (FFTPACK in real, core/fftpack.py) multiplied
and transformed back, the peak found in a window and fitted (a Gaussian by
nlfitd, a parabola by nlfitr, or center1d), its error from Tonry & Davis'
antisymmetric part, and the shift turned into the observed velocity through the
template's known heliocentric velocity and both headers' corrections. Each sum
and product is a REAL where IRAF's is, which is what makes the shift's fourth
decimal and the velocity's second IRAF's.

Not ported: the interactive mode, the .gki metacode of the batch plots, and the
sinc and deblend fits.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import fftpack, iraffmt

f32 = np.float32
C = 299792.5
CLN10 = 690297.74149142
PI = f32(3.1415926535897932385)
TWOPI = f32(6.2831853071795864769)
SQRTOF2 = f32(1.4142135623730950488)
INDEFR = None
INDEFD = 1.6e308

PARABOLA, GAUSSIAN, LORENTZIAN, CENTER1D, DEBLEND, SINC = 1, 2, 3, 4, 5, 6
FUNCS = ("parabola", "gaussian", "lorentzian", "center1d", "deblend", "sinc")
OBJ_ONLY, TEMP_ONLY, BOTH, NONE = 1, 2, 3, 4
WHICH = ("object", "template", "both", "none")
RB_OBJ, RB_TEMP, RB_SMALL, RB_BIG = 1, 2, 3, 4
REBINS = ("object", "template", "smallest", "largest")
OF_SHORT, OF_LONG, OF_NOLOG, OF_NOGKI, OF_TXTONLY, OF_STXTONLY = 1, 2, 3, 4, 5, 6
VERBOSE = ("short", "long", "nolog", "nogki", "txtonly", "stxtonly")
FTYPES = ("square", "ramp", "welch", "hanning")
SQUARE, RAMP, WELCH, HANNING = 1, 2, 3, 4
OBJECT_SPECTRUM, REFER_SPECTRUM = 1, 2
ALL_SPECTRUM, PIXELS, LAMBDA = 0, 10, 11
OK, ERR = 0, -1
ERR_READ, ERR_FIT, ERR_RVCOR = 10, 11, 12
DCNO, DCLINEAR, DCLOG, DCFUNC = -1, 0, 1, 2
MAXTEMPS = 702
TF_OLDFITS = 1


class FxcorError(Exception):
    """call error(): the task stops."""


def strdic(word: str, words) -> int:
    """strdic: the 1-based index of the word an abbreviation names, 0 if none."""
    word = word.strip()
    hits = [i for i, w in enumerate(words, 1) if w.startswith(word)] if word else []
    exact = [i for i in hits if words[i - 1] == word]
    if exact:
        return exact[0]
    return hits[0] if len(hits) == 1 else 0


def nint(x) -> int:
    x = float(x)
    return int(math.floor(x + 0.5)) if x >= 0 else -int(math.floor(-x + 0.5))


LOG10E = 0.43429448190325182765


def log10(x) -> float:
    """log10 as IRAF's binaries compute it: f2c's r_lg10 and d_lg10 (libf2c),
    log10e * log(x) in double -- a last bit away from libm's log10 at times."""
    return LOG10E * math.log(float(x))


def rlog10(x) -> np.float32:
    """log10 of a real, into a real: computed in double and rounded where it is
    stored."""
    return f32(log10(x))


def dex(cv) -> float:
    """rvutil's dex: 10 ** cv for a real cv, in double."""
    ln10 = 2.30258509299404
    if float(cv) * ln10 > 512:
        raise FxcorError("Floating overflow would have been tripped.")
    return math.exp(float(cv) * ln10)


def fp_equalr(x, y) -> bool:
    from .plotgraph import fp_equalr as eq

    return eq(x, y)


# ------------------------------------------------------------------ printing

_SPEC = re.compile(r"%(?:(\d+)t|(-?)(\d*)(?:\.(\d+))?([sdfgbceH])|%)")


def fprintf(template: str, *args) -> str:
    """IRAF's fprintf for what fxcor writes: %Nt counts from the line's start, an
    INDEF (None) prints INDEF in any conversion, and a string given to a numeric
    conversion is printed as it is (what IRAF makes of pargb under %g, of a real
    under %b and of INDEF under %d)."""
    out = ""
    values = iter(args)
    pos = 0
    for match in _SPEC.finditer(template):
        out += template[pos:match.start()]
        pos = match.end()
        column, minus, width, decpl, conv = match.groups()
        if match.group(0) == "%%":
            out += "%"
            continue
        if column:
            line = len(out[out.rfind("\n") + 1:].expandtabs(8))
            out += " " * max(0, int(column) - 1 - line)
            continue
        value = next(values)
        if conv == "s":
            text = str(value)
            if decpl:
                text = text[:int(decpl)]
        elif isinstance(value, str):
            text = value
        elif value is None or (isinstance(value, float) and not math.isfinite(value)):
            text = "INDEF"
        elif conv == "d":
            text = str(int(value))
        elif conv == "c":
            text = chr(value) if isinstance(value, int) else str(value)
        elif conv == "b":
            text = "yes" if value else "no"
        else:
            double = isinstance(value, float) and not isinstance(value, np.float32)
            text = iraffmt.printf(float(value), conv, int(decpl) if decpl else None,
                                  width=int(width) if width else None, double=double)
        if width:
            text = text.ljust(int(width)) if minus else text.rjust(int(width))
        out += text
    return out + template[pos:]


# ------------------------------------------------------------------ the sample

@dataclass
class Sample:
    """The sample structure: regions of a spectrum to correlate."""

    count: int = ALL_SPECTRUM
    units: int = 0
    srange: list = field(default_factory=list)
    erange: list = field(default_factory=list)

    def load(self, s: str, dcflag: int, pixcorr: bool) -> int:
        """rv_load_sample."""
        ip = 0
        n = len(s)

        def at(i):
            return s[i] if i < n else ""

        if not at(ip).isdigit():
            ip += 1
        self.srange, self.erange = [], []
        while at(ip) != "":
            for j in (1, 2):
                while at(ip) in (" ", "\t"):
                    ip += 1
                buf = ""
                while at(ip) == "." or at(ip).isdigit():
                    buf += at(ip)
                    ip += 1
                    if at(ip) == "":
                        break
                value = f32(iraffmt.ctod(buf) or 0.0) if buf else f32(0.0)
                if j == 1:
                    self.srange.append(value)
                    while True:
                        ip += 1
                        if at(ip).isdigit() or at(ip) == "":
                            break
                else:
                    self.erange.append(value)
            if at(ip) != "":
                while True:
                    ip += 1
                    if at(ip).isdigit() or at(ip) == "":
                        break
            if at(ip) == "":
                break
        while len(self.erange) < len(self.srange):
            self.erange.append(f32(0.0))
        self.count = len(self.srange)
        if dcflag == -1 or pixcorr:
            self.units = PIXELS
        else:
            c = s[:1]
            units = LAMBDA if (c in ("a", "A") or c.isdigit()) else \
                PIXELS if c in ("p", "P") else ERR
            if self.units and self.units != units:
                raise FxcorError("Range units are mixed from previous entry.")
            self.units = units
        if self.units == ERR:
            raise FxcorError("Unable to determine range units in range string.")
        for i in range(1, self.count):
            j = i
            while j > 0 and self.srange[j] < self.srange[j - 1]:
                self.srange[j - 1], self.srange[j] = self.srange[j], self.srange[j - 1]
                self.erange[j - 1], self.erange[j] = self.erange[j], self.erange[j - 1]
                j -= 1
        return OK

    def text(self, dcflag: int, pixcorr: bool) -> str:
        """rv_make_range_string."""
        if self.count == ALL_SPECTRUM:
            return "*"
        if self.units == PIXELS or dcflag == -1 or pixcorr:
            self.units = PIXELS
            out = "P"
        else:
            out = "A"
        return out + ",".join(fprintf("%-.2f-%-.2f", self.srange[i], self.erange[i])
                              for i in range(self.count))


# ------------------------------------------------------------------ the arithmetic

def fft_pow2(n: int) -> int:
    for i in range(1, 32):
        if 2 ** i >= n:
            return 2 ** i
    return 0


def cosbel(v: np.ndarray, start: int, npts: int, percent) -> None:
    """fft_cosbel, forward: the ends of v[start:start+npts] tapered."""
    if percent is None:
        return
    nd = int(f32(f32(npts) * f32(percent)))
    for i in range(1, nd + 1):
        f = f32((1.0 - math.cos(float(f32(f32(f32(i - 1) * PI) / f32(nd))))) / 2.0)
        index = npts - i + 1
        v[start + i - 1] = f32(f * v[start + i - 1])
        v[start + index - 1] = f32(f * v[start + index - 1])


def avgpix(data) -> np.float32:
    total = 0.0
    for v in data:
        total += float(v)
    return f32(total / float(len(data)))


def assqr(data) -> np.float32:
    total = f32(0.0)
    for v in data:
        v = f32(v)
        total = f32(total + f32(v * v))
    return total


def realft(data: np.ndarray, n: int, isign: int) -> None:
    """numrep's realft on 2n reals, by FFTPACK."""
    plan = fftpack.rffti(2 * n)
    if isign == 1:
        fftpack.rfftf(data, plan)
        last = data[2 * n - 1]
        for j in range(2 * n - 1, 2, -2):
            data[j] = -data[j - 1]
            data[j - 1] = data[j - 2]
        data[1] = last
    else:
        two = f32(2.0)
        data[0] = f32(data[0] / two)
        last = f32(data[1] / two)
        for j in range(2, 2 * n - 1, 2):
            data[j - 1] = f32(data[j] / two)
            data[j] = f32(-data[j + 1] / two)
        data[2 * n - 1] = last
        fftpack.rfftb(data, plan)


def twofft(data1, data2, n: int):
    """numrep's twofft: both transforms by cfftf, their imaginary parts negated."""
    plan = fftpack.cffti(n)
    fft1 = np.zeros(2 * n, f32)
    fft2 = np.zeros(2 * n, f32)
    fft1[0::2] = data1[:n]
    fft2[0::2] = data2[:n]
    fftpack.cfftf(fft1, plan)
    fftpack.cfftf(fft2, plan)
    fft1[1::2] = -fft1[1::2]
    fft2[1::2] = -fft2[1::2]
    return fft1, fft2


def cgauss1d(x, p) -> np.float32:
    """rvfuncs' cgauss1d, in real."""
    d = f32(f32(x) - p[1])
    r2 = f32(f32(d * d) / f32(f32(2.0) * p[2]))
    if abs(r2) > 25.0:
        return f32(p[3])
    return f32(float(p[0]) * math.exp(-float(r2)) + float(p[3]))


def d_cgauss1d(x: float, p) -> float:
    d = x - p[1]
    r2 = d * d / (2.0 * p[2])
    if abs(r2) > 25.0:
        return p[3]
    return p[0] * math.exp(-r2) + p[3]


def d_cdgauss1d(x: float, p):
    dx = x - p[1]
    r2 = dx * dx / (2.0 * p[2])
    if abs(r2) > 25.0:
        return p[3], [0.0, 0.0, 0.0, 1.0]
    d1 = math.exp(-r2)
    z = p[0] * d1
    return z + p[3], [d1, z * dx / p[2], z * r2 / p[2], 1.0]


def lorentz(x, p) -> np.float32:
    """rvfuncs' lorentz, in real: p[2] is the FWHM."""
    d = f32(f32(x) - p[1])
    h = f32(p[2] / f32(2.0))
    r2 = f32(f32(d * d) + f32(h * h))
    if r2 != 0.0:
        return f32(f32(p[0] * f32(h / r2)) + p[3])
    return f32(p[3])


def dlorentz(x, p):
    x = f32(x)
    dl = f32(f32(x - p[1]) * f32(x - p[1]))
    hp = f32(f32(0.5) * p[2])
    d2 = f32(dl + f32(hp * hp))
    if d2 == 0.0:
        return f32(p[3]), np.array([0.0, 0.0, 0.0, 1.0], f32)
    h = f32(p[2] / f32(2.0))
    dd = f32(d2 * d2)
    der = np.array([
        f32(h / d2),
        f32(f32(f32(f32(p[0] * p[2]) / f32(2.0)) * f32(f32(2.0) * f32(x - p[1]))) / dd),
        f32(f32(p[0] / f32(f32(2.0) * d2))
            - f32(f32(f32(f32(p[0] * p[2]) * p[2]) / f32(2.0)) / dd)),
        f32(1.0)], f32)
    return f32(f32(p[0] * f32(h / d2)) + p[3]), der


def pow_ri(x, n: int) -> float:
    """libf2c's pow_ri: a real to an integer power, by squaring, in double."""
    result, x = 1.0, float(x)
    if n < 0:
        n, x = -n, 1.0 / x
    while n:
        if n & 1:
            result *= x
        n >>= 1
        if n:
            x *= x
    return result


def polyfit(x, p) -> np.float32:
    """rvfuncs' polyfit: x**(i-1) is f2c's pow_ri, so each term is a double."""
    r = f32(0.0)
    for i in range(1, len(p)):
        r = f32(float(r) + pow_ri(x, i) * float(p[i]))
    return f32(p[0] + r)


def dpolyfit(x, p):
    der = np.zeros(len(p), f32)
    der[0] = 1.0
    z = f32(0.0)
    for i in range(1, len(p)):
        der[i] = f32(pow_ri(x, i))
        z = f32(float(z) + pow_ri(x, i) * float(p[i]))
    return f32(p[0] + z), der


def fit_weight(dist, width, wexp) -> np.float32:
    if wexp == 0.0:
        return f32(1.0)
    base = max(f32(0.0), f32(f32(1.0) - f32(f32(dist) / f32(f32(width) / f32(2.0)))))
    if base > 0.0:
        return f32(float(base) ** float(f32(wexp)))
    return f32(0.0)


def parab(x, y):
    """rvfparab's parab: the parabola through three points, in real."""
    x1, x2, x3 = (f32(v) for v in x)
    y1, y2, y3 = (f32(v) for v in y)
    c3 = f32(f32(f32(f32(y1 - y2) * f32(x2 - x3)) / f32(x1 - x2)) - f32(y2 - y3))
    q = f32(f32(f32(f32(f32(x1 * x1) - f32(x2 * x2)) * f32(x2 - x3)) / f32(x1 - x2))
            - f32(f32(x2 * x2) - f32(x3 * x3)))
    c3 = f32(c3 / q)
    c2 = f32(f32(y1 - y2) - f32(c3 * f32(f32(x1 * x1) - f32(x2 * x2))))
    c2 = f32(c2 / f32(x1 - x2))
    c1 = f32(f32(y1 - f32(c2 * x1)) - f32(c3 * f32(x1 * x1)))
    return [c1, c2, c3]


def getshift(data) -> int:
    """rv_getshift, MAXIMUM: the 1-based index of the first maximum."""
    best, imax = data[0], 1
    for i in range(1, len(data)):
        if data[i] > best:
            best, imax = data[i], i + 1
    return imax


# ------------------------------------------------------------------ spectra

def _ctod(text) -> float | None:
    """sscan + gargd: a number, sexagesimal included."""
    text = str(text).strip()
    value = iraffmt.ctod(text)
    if value is None:
        m = re.match(r"\s*[+-]?[\d.:]+(?:[eEdD][+-]?\d+)?", text)
        value = iraffmt.ctod(m.group(0)) if m else None
    return value


@dataclass
class Read:
    """What rv_read leaves: the data, W0, W1, SN, DC, AP, the title and the header."""

    y: np.ndarray
    w0: np.float32
    w1: np.float32
    dc: int
    ap: int
    title: str
    header: object
    nspec: int


class Images:
    """immap and smw_openim, kept open for the run: the file read once."""

    def __init__(self, dispaxis: int, nsum: int) -> None:
        self.cache = {}
        self.dispaxis, self.nsum = dispaxis, nsum

    def path(self, name: str) -> Path | None:
        for p in (Path(name), Path(f"{name}.fits"), Path(f"{name}.fit")):
            if p.is_file():
                return p
        return None

    def open(self, name: str):
        from . import splot

        if name not in self.cache:
            p = self.path(name)
            if p is None:
                raise FileNotFoundError(name)
            self.cache[name] = splot.open_image(str(p), self.dispaxis,
                                                (self.nsum, self.nsum))
        return self.cache[name]

    def forget(self, name: str) -> None:
        self.cache.pop(name, None)


def shdr_linear(sh, w0, w1, sn: int, dc: int, interp: str):
    """shdr_linear: the spectrum on sn pixels evenly from w0 to w1 (in log10 for
    DCLOG), each the mean of rv.interp's interpolant over the pixel."""
    from .sarith import _interpolant, _mean

    w0, w1 = f32(w0), f32(w1)
    y = np.asarray(sh.y, f32)
    if sh.dc == dc and fp_equalr(sh.w0, w0) and fp_equalr(sh.w1, w1) and sh.sn == sn:
        return y
    asi = _interpolant(y, interp)
    n = sh.sn
    xmin, xmax = 0.5, n + 0.5
    n = sn
    if dc == DCLOG:
        w0l = log10(float(w0))
        wp = (log10(float(w1)) - log10(float(w0))) / (n - 1)

        def world(x):
            return 10.0 ** (w0l + (x - 1) * wp)
    else:
        wp = float(f32(f32(w1 - w0) / f32(n - 1)))

        def world(x):
            return float(w0) + (x - 1) * wp
    b = f32(max(xmin, min(xmax, sh.wl(world(0.5)))) + 1)
    out = np.empty(n, f32)
    for i in range(1, n + 1):
        a = b
        b = f32(max(xmin, min(xmax, sh.wl(world(i + 0.5)))) + 1)
        out[i - 1] = _mean(asi, a, b)
    return out


# ------------------------------------------------------------------ the task

@dataclass
class Settings:
    """fxcor's parameters, its psets' and the rv package's."""

    apertures: str = "*"
    continuum: str = "both"
    filter: str = "none"
    rebin: str = "smallest"
    pixcorr: bool = False
    osample: str = "*"
    rsample: str = "*"
    apodize: float = 0.2
    function: str = "gaussian"
    width: float | None = None
    height: float = 0.0
    peak: bool = False
    minwidth: float = 3.0
    maxwidth: float = 21.0
    weights: float = 1.0
    background: float | None = 0.0
    window: float | None = None
    wincenter: float | None = None
    output: str = ""
    verbose: str = "long"
    imupdate: bool = False
    observatory: str = "kpno"
    # continpars
    c_sample: str = "*"
    c_function: str = "spline3"
    naverage: int = 1
    order: int = 1
    replace: bool = False
    low_reject: float = 2.0
    high_reject: float = 2.0
    niterate: int = 10
    grow: float = 1.0
    # filtpars
    f_type: str = "ramp"
    cuton: int = 0
    cutoff: int = 0
    fullon: int = 0
    fulloff: int = 0
    # keywpars
    keywords: dict = field(default_factory=dict)
    # rv
    dispaxis: int = 1
    nsum: int = 1
    z_threshold: float = 0.2
    tolerance: float = 0.00001
    maxiters: int = 100
    interp: str = "poly5"


KEYWORDS = {"ra": "RA", "dec": "DEC", "ut": "UT", "utmiddle": "UTMIDDLE",
            "exptime": "EXPTIME", "epoch": "EPOCH", "date_obs": "DATE-OBS", "hjd": "HJD",
            "mjd_obs": "MJD-OBS", "vobs": "VOBS", "vrel": "VREL", "vhelio": "VHELIO",
            "vlsr": "VLSR", "vsun": "VSUN"}


class Fxcor:
    """The RV structure and the batch procedures that use it."""

    def __init__(self, s: Settings, sysid: str, version: str, user: str, host: str,
                 now: tuple[str, str] | None = None) -> None:
        self.s = s
        self.sysid, self.version, self.user, self.host = sysid, version, user, host
        self.now = now
        self.kw = {**KEYWORDS, **{k: v for k, v in s.keywords.items() if v}}
        self.images = Images(s.dispaxis, s.nsum)
        self.txt: list[str] | None = None
        self.log: list[str] | None = None
        self.stdout: list[str] = []
        self.stderr: list[str] = []
        self.updated: list[str] = []
        self.results: list[dict] = []
        # init_ptrs
        self.npts = self.rnpts = self.ccfnpts = 0
        self.ow0 = self.owpc = self.rw0 = self.rwpc = f32(0.0)
        self.ow2 = self.rw2 = f32(0.0)
        self.glob_w1 = self.glob_w2 = f32(0.0)
        self.printz = -1
        self.window = 20
        self.wincenter = self.winl = self.winr = None
        self.errcode = OK
        self.errcomments: str | None = None
        self.coeff = [f32(0.0)] * 4
        self.ecoeff = [f32(0.0)] * 4
        self.tempvel: list = []
        self.dcflag = 0
        self.deltav: np.float32 | None = f32(0.0)
        self.fitdone = False
        self.fwhm_y = None
        self.shift = self.sigma = self.height = self.fwhm = f32(0.0)
        self.r = self.disp = f32(0.0)
        self.error = 0.0
        self.vobs = self.vcor = self.hjd = self.mjd_obs = 0.0
        self.vrel = f32(0.0)
        self.pos = {"ra": 0.0, "dec": 0.0, "ep": 0.0, "ut": 0.0, "day": 0, "month": 0,
                    "year": 0}
        self._flags = 0
        self._int_time = 0.0
        self._ut_mid = 0.0
        self._days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        self.istart = self.iend = self.ishift = 0
        self.mresid = self.sresid = self.ccfvar = self.chisqr = f32(0.0)
        self.nfit = self.nfitpars = self.niter = self.binshift = 0
        self.ocont = self.rcont = None
        self.objcont = self.refcont = False
        self._wpc_short = None
        self._wpc_long = None

    # ---------------------------------------------------------------- messages

    def errmsg(self, text: str) -> None:
        """rv_errmsg."""
        self.stderr.append(text.split("\n")[0] + "\n" if "%" not in text else text)

    def comment(self, text: str, arg: str = "") -> None:
        """rv_err_comment."""
        if self.verbose in (OF_SHORT, OF_NOLOG, OF_TXTONLY, OF_STXTONLY):
            return
        if self.errcomments is None:
            self.errcomments = "\t"
        if "%" in text:
            self.errcomments += fprintf(text, arg) + "\n\t"
        else:
            self.errcomments += text.split("\n")[0] + "\n\t"

    # ---------------------------------------------------------------- setup

    def clpars(self, objects: list[str], templates: list[str]) -> None:
        """rv_open's files and rv_clpars."""
        s = self.s
        self.verbose = strdic(s.verbose, VERBOSE)
        if self.verbose == 0:
            raise FxcorError("`verbose' must be one of `short|long|nogki|nolog|txtonly'")
        out = s.output.strip()
        self.to_stdout = False
        if not out:
            self.errmsg("Warning: No spool file specified.")
        elif out == "STDOUT":
            self.txt, self.to_stdout = [], True
        else:
            self.txt = []
            if self.verbose not in (OF_SHORT, OF_NOLOG, OF_TXTONLY, OF_STXTONLY):
                self.log = []
        self.objects, self.templates = objects, templates
        self.nobjs, self.ntemps = len(objects), len(templates)
        self.imnum, self.tempnum = 1, 1
        self.apodize = f32(s.apodize)
        self.background = None if s.background is None else f32(s.background)
        self.fithght = f32(s.height)
        self.fitwidth = None if s.width is None else f32(s.width)
        self.minwidth, self.maxwidth = f32(s.minwidth), f32(s.maxwidth)
        self.peak, self.pixcorr = s.peak, s.pixcorr
        self.weights = f32(s.weights)
        self.winpar = None if s.window is None else f32(s.window)
        self.wincenpar = None if s.wincenter is None else f32(s.wincenter)
        self.continuum = strdic(s.continuum, WHICH)
        self.rebin = strdic(s.rebin, REBINS)
        self.filter = strdic(s.filter, WHICH)
        # filt_open read filtpars already
        self.cuton, self.cutoff = s.cuton, s.cutoff
        self.fullon, self.fulloff = s.fullon, s.fulloff
        self.filttype = strdic(s.f_type, FTYPES)
        if self.filter in (BOTH, OBJ_ONLY):
            if self.chk_filter(OBJECT_SPECTRUM) != OK:
                raise FxcorError("Invalid filter specification.")
        elif self.filter == TEMP_ONLY and self.chk_filter(REFER_SPECTRUM) != OK:
            raise FxcorError("Invalid filter specification.")
        self.fitfunc = strdic(s.function, FUNCS)
        if self.fitfunc in (SINC, DEBLEND, 0):
            raise FxcorError(f"function '{s.function}' is not ported")
        self.code = self.apnum_range(s.apertures)
        self.osample, self.rsample = Sample(), Sample()
        try:
            self.mask_regions()
        except FxcorError as error:
            self.errmsg(str(error))
            self.errmsg("Error getting masking regions.")
        from . import observatory as obsmod

        site = obsmod.find(s.observatory)
        if site is None:
            raise FxcorError("Error opening `observatory' database.")
        self.site, self.obsname = site, s.observatory

    def mask_regions(self) -> None:
        for text, sample, what in ((self.s.osample, self.osample, "osample"),
                                   (self.s.rsample, self.rsample, "rsample")):
            if text in ("", " "):
                raise FxcorError(f"`{what}' parameter specified as a NULL string")
            if text == "*":
                sample.count = ALL_SPECTRUM
            else:
                sample.load(text, self.dcflag, self.pixcorr)

    def chk_filter(self, which: int) -> int:
        con, coff, fon, foff = self.cuton, self.cutoff, self.fullon, self.fulloff
        if self.filter == BOTH or (which == OBJECT_SPECTRUM and self.filter == OBJ_ONLY) \
                or (which == REFER_SPECTRUM and self.filter == TEMP_ONLY):
            if con == 0 and coff == 0 and fon == 0 and foff == 0:
                return ERR
            if self.filttype == RAMP:
                if coff < con or fon < con or foff < coff or foff < fon or con > coff \
                        or fon > coff or coff > foff or fon > foff:
                    return ERR
            elif coff < con:
                return ERR
            return OK
        return ERR

    def _nspec(self, name: str) -> tuple[int, list[int]]:
        from . import shdr

        img = self.images.open(name)
        smw = img.smw
        aps = [shdr.shdr_open(smw, img.data, name, i, 1, None).ap
               for i in range(1, smw.nspec + 1)] if smw.format != shdr.ND else \
            list(range(1, smw.nspec + 1))
        return smw.nspec, aps

    def apnum_range(self, apnum: str) -> int:
        """rv_apnum_range and rv_verify_aps."""
        if apnum in ("", " "):
            self.errmsg("Aperture list specified as a NULL string")
            return ERR_READ
        oimage = self.objects[self.imnum - 1]
        if self.images.path(oimage) is None:
            self.errmsg("Object image does not exist.")
            return ERR_READ
        if apnum.startswith("*"):
            _, aplist = self._nspec(oimage)
        else:
            from .emsao import RvsaoError, decode_ranges

            try:
                aplist = decode_ranges(apnum)
            except (ValueError, RvsaoError):
                self.errmsg("Error decoding APNUM range string.")
                return ERR_READ
        timage = self.templates[self.tempnum - 1]
        if self.images.path(timage) is None:
            self.errmsg("Template image does not exist.")
            return ERR_READ
        onspec, oaps = self._nspec(oimage)
        tnspec, taps = self._nspec(timage)
        legal = OK
        if onspec == 1 and tnspec == 1 and not apnum.startswith("*"):
            self.errmsg("Aperture list cannot be applied to onedspec images.")
            legal = ERR_READ
        elif onspec == 1 and tnspec > 1:
            self.errmsg("Aperture list cannot be applied to template image.")
            legal = ERR_READ
        elif onspec > 1:
            if any(a not in oaps for a in aplist) or \
                    (tnspec > 1 and any(a not in taps for a in aplist)):
                self.errmsg("Requested aperture not present in object image.")
                legal = ERR_READ
        if legal == OK:
            self.aplist = list(aplist)
            self.apparam = apnum
            self.apnum = self.oapnum = self.aplist[0]
            self.numaps = len(aplist)
            self.curapnum = 1
        return legal

    # ---------------------------------------------------------------- reading

    def read(self, name: str, type_: int, crval1, crvaln, nnpts) -> Read | None:
        """rv_read."""
        from . import shdr

        img = self.images.open(name)
        smw = img.smw
        sh = shdr.shdr_open(smw, img.data, name, 1, 1, self.apnum)
        if self.pixcorr:
            sh.dc = DCNO
        if sh.dc != DCNO:
            try:
                sh.set_units("Angstroms")
            except shdr.ShdrError:
                self.errmsg(f"Spectrum units not supported: {sh.units}")
                return None
        if sh.ap != self.apnum:
            if type_ == REFER_SPECTRUM and smw.nspec == 1:
                self.comment("WARNING: Template image is only 1-D.")
            else:
                self.errmsg("Requested aperture number is out of range; "
                            f"apnum = {self.apnum}.")
                return None
        np_ = sh.sn if nnpts is None else nnpts
        w0 = f32(sh.w0) if crval1 is None else f32(crval1)
        w1 = f32(sh.w1) if crvaln is None else f32(crvaln)
        y = np.asarray(sh.y, f32)
        dc = sh.dc
        sw0, sw1 = f32(sh.w0), f32(sh.w1)
        if dc in (DCLINEAR, DCFUNC) or (dc == DCLOG and crvaln is not None):
            y = shdr_linear(sh, w0, w1, np_, DCLOG, self.s.interp)
            sw0, sw1, dc = w0, w1, DCLOG
        return Read(y, sw0, sw1, dc, sh.ap, sh.title, img.header, smw.nspec)

    def getim(self, name: str, type_: int, crval1=None, crvaln=None, nnpts=None) -> int:
        """rv_getim."""
        if name.strip() == "":
            self.errmsg("Null or blank image name specified.")
            return ERR_READ
        try:
            self.images.open(name)
        except (OSError, ValueError):
            self.errmsg(f"Error opening image '{name}'.\n")
            return ERR_READ
        sh = self.read(name, type_, crval1, crvaln, nnpts)
        if sh is None:
            return ERR_READ
        npts = sh.y.size
        if self.pixcorr:
            w0, wpc = f32(1), f32(1)
        else:
            w0 = rlog10(sh.w0)
            wpc = f32((log10(float(sh.w1)) - float(w0)) / (npts - 1))
        title = sh.title.replace(" ", "_")
        if type_ == OBJECT_SPECTRUM:
            self.opixy = sh.y.copy()
            self.dcflag = sh.dc
            self.npts = npts
            self.ow0, self.owpc = w0, wpc
            self.ow2 = f32(w0 + f32(f32(npts - 1) * wpc))
            self.oapnum = self.apnum
            self.deltav = f32(float(wpc) * CLN10) if self.dcflag != DCNO else None
            self.image = name
            self.objname = title
            self.objcont = False
            if self.continuum in (BOTH, OBJ_ONLY):
                self.do_continuum(OBJECT_SPECTRUM)
        else:
            self.rpixy = sh.y.copy()
            self.rapnum = sh.ap
            self.dcflag = sh.dc
            self.rnpts = npts
            self.rw0, self.rwpc = w0, wpc
            self.rw2 = f32(w0 + f32(f32(npts - 1) * wpc))
            self.rimage = name
            self.tempname = title
            key = self.kw["vhelio"]
            tvel = f32(_ctod(sh.header[key]) or 0.0) if key in sh.header else None
            while len(self.tempvel) < self.ntemps:
                self.tempvel.append(None)
            self.tempvel[self.tempnum - 1] = tvel
            self.refcont = False
            if self.continuum in (BOTH, TEMP_ONLY):
                self.do_continuum(REFER_SPECTRUM)
        self.glob_w1 = min(self.ow0, self.rw0)
        self.glob_w2 = max(self.ow2, self.rw2)
        return OK

    def imtitle(self, name: str) -> str:
        img = self.images.open(name)
        return str(img.smw.title).replace(" ", "_")

    def imtempvel(self, name: str):
        img = self.images.open(name)
        key = self.kw["vhelio"]
        return f32(_ctod(img.header[key]) or 0.0) if key in img.header else None

    def do_continuum(self, which: int) -> None:
        """do_continuum: ICFIT in real on the pixels, the fit subtracted."""
        from . import sfit

        if which == OBJECT_SPECTRUM:
            if self.continuum in (TEMP_ONLY, NONE):
                return
            data, n = self.opixy, self.npts
        else:
            if self.continuum in (OBJ_ONLY, NONE):
                return
            data, n = self.rpixy, self.rnpts
        s = self.s
        x = np.arange(1, n + 1, dtype=f32)
        spec = {"function": s.c_function, "order": s.order,
                "sample": s.c_sample if s.c_sample.strip() else "*",
                "naverage": s.naverage, "low_reject": s.low_reject,
                "high_reject": s.high_reject, "niterate": s.niterate, "grow": s.grow}
        y = np.asarray(data, f32).copy()
        out, _, _ = sfit.fit(x, y, spec, "difference", s.replace)
        if s.replace:
            data[:] = y
        if which == OBJECT_SPECTRUM:
            self.ocont, self.objcont = np.asarray(out, f32), True
        else:
            self.rcont, self.refcont = np.asarray(out, f32), True

    def read_template_list(self) -> int:
        if self.ntemps > MAXTEMPS:
            self.stderr.append(f"Too many images in template list (MAXTEMPS={MAXTEMPS})")
            return ERR_READ
        self.tempvel = [None] * self.ntemps
        for i, name in enumerate(self.templates, 1):
            self.tempnum = i
            try:
                self.tempvel[i - 1] = self.imtempvel(name)
            except (OSError, ValueError) as error:
                raise FxcorError(f"rv_imtempvel: Error opening image `{name}'.") \
                    from error
        self.tempnum = 1
        if self.getim(self.templates[0], REFER_SPECTRUM) == ERR_READ:
            raise FxcorError("Error reading template.")
        self.tempcode = 1
        return self.ntemps

    # ---------------------------------------------------------------- data check

    def force_which(self):
        which = OBJECT_SPECTRUM
        w0, wpc, npts = self.rw0, self.rwpc, self.rnpts
        if fp_equalr(w0, self.ow0) and fp_equalr(wpc, self.owpc):
            return False, which, w0, wpc, npts
        if self.rebin == RB_OBJ:
            which = REFER_SPECTRUM
        elif self.rebin == RB_TEMP:
            which = OBJECT_SPECTRUM
        elif self.rebin == RB_SMALL:
            which = REFER_SPECTRUM if abs(self.owpc) < abs(self.rwpc) else OBJECT_SPECTRUM
        elif self.rebin == RB_BIG:
            which = REFER_SPECTRUM if abs(self.owpc) > abs(self.rwpc) else OBJECT_SPECTRUM
        stat = False
        if which == REFER_SPECTRUM:
            w0, wpc = self.ow0, self.owpc
            q = f32(f32(self.rw0 - w0) / wpc)
            i = int(f32(q + f32(0.999))) if f32(self.rwpc / self.owpc) > 0 else int(q)
            w0 = f32(w0 + f32(f32(i) * wpc))
            npts = int(f32(f32(f32(self.rw2 - w0) / wpc) + f32(1)))
            stat = not fp_equalr(w0, self.rw0) or not fp_equalr(wpc, self.rwpc)
        else:
            w0, wpc = self.rw0, self.rwpc
            q = f32(f32(self.ow0 - w0) / wpc)
            i = int(f32(q + f32(0.999))) if f32(self.rwpc / self.owpc) > 0 else int(q)
            w0 = f32(w0 + f32(f32(i) * wpc))
            npts = int(f32(f32(f32(self.ow2 - w0) / wpc) + f32(1)))
            stat = not fp_equalr(w0, self.ow0) or not fp_equalr(wpc, self.owpc)
        return stat, which, w0, wpc, npts

    def force_rebin(self) -> int:
        if self.dcflag == -1:
            return OK
        stat, which, w0, wpc, npts = self.force_which()
        if not stat:
            return OK
        w2 = f32(w0 + f32(f32(npts - 1) * wpc))
        w2 = f32(10.0 ** float(w2))
        w0 = f32(10.0 ** float(w0))
        if which == OBJECT_SPECTRUM:
            self.getim(self.image, OBJECT_SPECTRUM, w0, w2, npts)
        else:
            self.getim(self.rimage, REFER_SPECTRUM, w0, w2, npts)
        self.deltav = f32(float(wpc) * CLN10)
        self.glob_w1 = min(self.ow0, self.rw0)
        self.glob_w2 = max(self.ow2, self.rw2)
        return OK

    def data_check(self) -> int:
        """rv_data_check."""
        if self.ow0 == 1.0 and self.owpc == 1.0 and self.dcflag != -1:
            self.dcflag = -1
            self.rw0 = self.rwpc = f32(1.0)
        if self.rw0 == 1.0 and self.rwpc == 1.0 and self.dcflag != -1:
            self.dcflag = -1
            self.ow0 = self.owpc = f32(1.0)
        if self.force_rebin() != OK:
            self.comment("Data cannot be put on same WPC dispersion.")
            return ERR_FIT
        if self.filter == BOTH:
            if self.chk_filter(OBJECT_SPECTRUM) != OK or \
                    self.chk_filter(REFER_SPECTRUM) != OK:
                return ERR_FIT
        elif self.filter == OBJ_ONLY:
            if self.chk_filter(OBJECT_SPECTRUM) != OK:
                return ERR_FIT
        elif self.filter == TEMP_ONLY and self.chk_filter(REFER_SPECTRUM) != OK:
            return ERR_FIT
        if self.dcflag != -1:
            self.deltav = f32(float(self.owpc) * CLN10)
        self.glob_w1 = min(self.ow0, self.rw0)
        self.glob_w2 = max(self.ow2, self.rw2)
        for sample, n, what in ((self.osample, self.npts, "Object"),
                                (self.rsample, self.npts, "Temp")):
            if sample.count == ALL_SPECTRUM:
                continue
            c = sample.count - 1
            if sample.units == PIXELS or self.dcflag == -1:
                srange, erange = int(sample.srange[0]), int(sample.erange[c])
                sample.srange[0] = f32(min(srange, n))
                sample.erange[c] = f32(max(erange, 1))
            else:
                w1, w2 = f32(dex(self.glob_w1)), f32(dex(self.glob_w2))
                sample.srange[0] = min(max(sample.srange[0], w1), w2)
                sample.erange[c] = max(min(sample.erange[c], w2), w1)
            if sample.srange[0] == sample.erange[c]:
                self.comment(f"{what} `sample' range is out of bounds, using entire "
                             "spectrum.")
                sample.count = ALL_SPECTRUM
        return OK

    # ---------------------------------------------------------------- the ccf

    def prep_samples(self, sample: Sample, data: np.ndarray, npts: int) -> None:
        def place(value) -> int:
            if sample.units == PIXELS:
                return int(f32(f32(value) - self.glob_w1) + f32(1))
            return nint((log10(float(value)) - float(self.glob_w1))
                        / float(self.owpc)) + 1

        size = data.size
        left = 1
        right = place(sample.srange[0])
        for i in range(1, sample.count + 2):
            for j in range(left, right + 1):
                if 1 <= j <= size:
                    data[j - 1] = 0.0
            if i == sample.count + 1:
                return
            if sample.units == PIXELS:
                left = int(f32(f32(sample.erange[i - 1]) - self.glob_w1) + f32(1)) + 1
            else:
                left = place(sample.erange[i - 1])
            if right >= 1:
                cosbel(data, right - 1, left - right + 1, self.apodize)
            right = npts if i == sample.count else place(sample.srange[i])

    def prep_spec(self, sample: Sample, npts: int, fnpts: int, datanpts: int,
                  data: np.ndarray, ishift: int) -> np.ndarray:
        if ishift < 0:
            raise FxcorError("Negative shift found preparing spectrum.")
        tform = np.zeros(fnpts, f32)
        tform[ishift:ishift + datanpts] = data[:datanpts][:max(0, fnpts - ishift)]
        if sample.count != ALL_SPECTRUM:
            self.prep_samples(sample, tform, npts)
        else:
            cosbel(tform, ishift, datanpts, self.apodize)
        if fnpts != npts:
            tp = tform[:npts].copy()
            tform[:] = 0
            iremain = (fnpts - npts) // 2
            tform[iremain:iremain + npts] = tp
        dc = avgpix(tform)
        return (tform - dc).astype(f32)

    def normalize(self, data: np.ndarray) -> None:
        rms = f32(np.sqrt(f32(assqr(data) / f32(data.size))))
        if rms != 0.0:
            data[:] = (data / rms).astype(f32)

    def filter_fft(self, fft: np.ndarray, n: int) -> None:
        """rv_filter on n complex values."""
        cuton, cutoff, fullon, fulloff = self.cuton, self.cutoff, self.fullon, self.fulloff
        t = self.filttype
        if t == SQUARE:
            for i in range(1, cuton + 1):
                fft[2 * (i - 1)] = fft[2 * (i - 1) + 1] = 0.0
            j = cutoff * 2
            for _ in range(cutoff, n + 1):
                if j + 1 < fft.size:
                    fft[j] = fft[j + 1] = 0.0
                j += 2
            return
        for i in range(1, n + 1):
            j = 2 * (i - 1)
            if t == RAMP:
                if i < cuton or i > fulloff:
                    fft[j] = fft[j + 1] = 0.0
                if cuton <= i <= fullon:
                    frac = f32(f32(i - cuton) / f32(fullon - cuton))
                    fft[j], fft[j + 1] = f32(fft[j] * frac), f32(fft[j + 1] * frac)
                if cutoff <= i <= fulloff:
                    frac = f32(f32(1.0) - f32(f32(i - cutoff) / f32(fulloff - cutoff)))
                    fft[j], fft[j + 1] = f32(fft[j] * frac), f32(fft[j + 1] * frac)
            else:
                npts = cutoff - cuton + 1
                if i < cuton or i > cutoff:
                    fft[j] = fft[j + 1] = 0.0
                    continue
                k = i - cuton
                if t == WELCH:
                    q = f32(f32(f32(k) - f32(f32(0.5) * f32(npts - 1)))
                            / f32(f32(0.5) * f32(npts + 1)))
                    frac = max(f32(0.0), f32(f32(1.0) - f32(q * q)))
                else:
                    frac = f32(0.5 * (1.0 - math.cos(float(f32(TWOPI * f32(k)))
                                                     / float(npts - 1))))
                    frac = max(f32(0.0), frac)
                fft[j], fft[j + 1] = f32(fft[j] * frac), f32(fft[j + 1] * frac)

    def correl(self, data1, data2, npts: int) -> np.ndarray:
        """rv_correl."""
        fft, ans = twofft(data1, data2, npts)
        ans = np.concatenate([ans, np.zeros(2, f32)])
        if self.filter in (OBJ_ONLY, BOTH):
            self.filter_fft(fft, npts // 2)
        if self.filter in (TEMP_ONLY, BOTH):
            self.filter_fft(ans, npts // 2)
        no2 = f32(npts // 2)
        fft = np.concatenate([fft, np.zeros(2, f32)])
        for i in range(2, npts + 3, 2):
            dum = ans[i - 2]
            a, b = fft[i - 2], fft[i - 1]
            ans[i - 2] = f32(f32(f32(a * dum) + f32(b * ans[i - 1])) / no2)
            ans[i - 1] = f32(f32(f32(b * dum) - f32(a * ans[i - 1])) / no2)
        ans[1] = ans[npts]
        work = ans[:npts].copy()
        realft(work, npts // 2, -1)
        return (work / f32(npts)).astype(f32)

    def fftcorr(self) -> None:
        """rv_fftcorr."""
        npts = int(f32(f32(f32(self.glob_w2 - self.glob_w1) / self.owpc) + f32(1)))
        npts = max(npts, max(self.npts, self.rnpts))
        fnpts = fft_pow2(npts)
        self.ccfnpts = fnpts
        odata = self.ocont if self.objcont else self.opixy
        if self.ow0 == self.glob_w1 or self.dcflag == -1:
            ishift = 0
        else:
            ishift = nint(f32(f32(self.ow0 - self.glob_w1) / self.owpc))
        wkobj = self.prep_spec(self.osample, npts, fnpts, self.npts, odata, ishift)
        rdata = self.rcont if self.refcont else self.rpixy
        if self.rw0 == self.glob_w1 or self.dcflag == -1:
            ishift = 0
        else:
            ishift = nint(f32(f32(self.rw0 - self.glob_w1) / self.rwpc))
        wkref = self.prep_spec(self.rsample, npts, fnpts, self.rnpts, rdata, ishift)
        self.normalize(wkobj)
        self.normalize(wkref)
        ans = self.correl(wkobj, wkref, fnpts)
        self.wrky = ans.copy()
        self.wrkx = np.array([f32(i - fnpts // 2 - 1) for i in range(1, fnpts + 1)], f32)
        h = fnpts // 2
        self.wrky = np.concatenate([self.wrky[h:2 * h], self.wrky[:h]]).astype(f32)

    # ---------------------------------------------------------------- velocity

    def vel2shift(self, vel) -> np.float32 | None:
        if self.dcflag == 0:
            lam = f32(self.rw0 + f32(f32(self.rwpc * f32(self.rnpts - 1)) / f32(2.0)))
            return f32(float(f32(vel)) / C * float(lam) / float(self.rwpc))
        if self.dcflag == 1:
            return f32(log10(float(f32(vel)) / C + 1) / float(self.rwpc))
        return None

    def shift2vel(self, shift) -> float | None:
        if self.dcflag == 0:
            dl = float(f32(f32(shift) * self.rwpc))
            lam = float(f32(self.rw0 + f32(f32(self.rwpc * f32(self.rnpts - 1))
                                          / f32(2.0))))
            return float(f32(dl / lam * C))
        if self.dcflag == 1:
            return C * (dex(f32(self.rwpc * f32(shift))) - 1.0)
        return None

    def gwindow(self) -> tuple[int, int]:
        """rv_gwindow, a new centre computed."""
        if self.winpar is None:
            self.window = 20
        elif self.dcflag == -1:
            self.window = int(self.winpar)
        else:
            self.window = max(2, nint(self.vel2shift(self.winpar)))
        npts = 2 * self.window
        y = self.wrky
        n = self.ccfnpts
        if self.wincenpar is None:
            self.wincenter = getshift(y[:n])
        elif self.dcflag == -1:
            self.wincenter = int(f32(f32(n // 2) + self.wincenpar)) + 1
        else:
            self.wincenter = int(n // 2 + nint(self.vel2shift(self.wincenpar))) + 1
            tv = self.tempvel[self.tempnum - 1]
            if tv is not None:
                self.wincenter = int(f32(f32(self.wincenter) - self.vel2shift(tv)))
        istart = self.wincenter + 1 - self.window
        if self.window > n // 2:
            self.window = 20
            self.comment("Warning: Window too large - reset to 20 lags.")
        if self.wincenter > n:
            self.wincenter = getshift(y[:n])
            self.comment("Warning: Wincenter too large - reset to max peak.")
            istart = self.wincenter + 1 - self.window
        x = self.wrkx
        if self.wincenter - self.window < 1:
            self.winl = int(x[0])
            self.winr = self.winl + self.window
            istart = 1
        elif self.wincenter + self.window > n:
            self.winl = int(x[n - self.window - 1])
            self.winr = int(x[n - 1])
            istart = n - self.window
        else:
            self.winl = int(x[self.wincenter - self.window - 1])
            self.winr = int(x[self.wincenter + self.window - 1])
        npts = self.winr - self.winl + 1
        return istart, npts

    def batch_xcor(self) -> None:
        """rv_batch_xcor: the correlation and the fit of its peak."""
        self.errcomments = None
        self.fitdone = False
        self.fftcorr()
        istart, npts = self.gwindow()
        y = self.wrky
        ishift = getshift(y[istart - 1:istart - 1 + npts]) + istart - 1
        if self.fitwidth is not None:
            if self.fitwidth < self.minwidth:
                self.fitwidth = f32(int(self.minwidth))
            elif self.fitwidth > self.maxwidth:
                self.fitwidth = f32(int(self.maxwidth))
            half = int(f32(self.fitwidth / f32(2)))
            istart = ishift - half
            if f32(f32(self.fitwidth / f32(2.)) - f32(half)) > 0.0:
                iend = ishift + half
            else:
                iend = ishift + int(f32(f32(self.fitwidth / f32(2)) - f32(1)))
            npts = iend - istart + 1
            shift, sigma = self.fit(istart, iend, npts, ishift)
            if self.errcode == ERR_FIT:
                self.comment("Fit did not converge.")
                return
            self.shift, self.sigma = shift, sigma
            self.rvcorrect(shift)
        else:
            if not self.peak:
                self.yfit(self.fithght)
            else:
                self.yfit(f32(self.fithght * y[ishift - 1]))

    def yfit(self, yv) -> None:
        """rv_yfit."""
        x, y = self.wrkx, self.wrky
        npts = self.winr - self.winl + 1
        center = f32(f32(self.ccfnpts // 2 + 1) + x[self.wincenter - 1])
        i = int(f32(center - f32(self.window)))
        ishift = getshift(y[i - 1:i - 1 + npts]) + i - 1
        sregion = eregion = f32(0.0)
        k = 0
        while y[ishift - k - 1] > yv and k <= npts:
            sregion = x[ishift - k - 1]
            k += 1
        k = 0
        while y[ishift + k - 1] > yv and k <= npts:
            eregion = x[ishift + k - 1]
            k += 1
        n = self.ccfnpts
        istart = int(f32(f32(n // 2 + 1) + sregion))
        iend = int(f32(f32(n // 2 + 1) + eregion))
        npts = iend - istart + 1
        istart, iend, ishift, npts = self.fix_window(f32(1.0), f32(n), yv, istart, iend,
                                                     ishift, npts)
        shift, sigma = self.fit(istart, iend, npts, ishift)
        if self.errcode == ERR_FIT:
            self.comment("Fit did not converge")
            return
        self.shift, self.sigma = shift, sigma
        self.rvcorrect(shift)

    def fix_window(self, x1, x2, yv, istart, iend, ishift, npts):
        y = self.wrky
        if npts < self.minwidth:
            np1 = int(f32(self.minwidth - f32(npts)))
            istart -= np1 // 2
            iend += np1 // 2
            if np1 % 2 == 1:
                iend += 1
        elif npts > self.maxwidth:
            np1 = int(f32(f32(npts) - self.maxwidth))
            istart += np1 // 2
            iend -= np1 // 2
            if np1 % 2 == 1:
                iend -= 1
        npts = iend - istart + 1
        if npts > self.minwidth:
            i = istart
            while y[i - 1] < yv and i <= ishift:
                i += 1
            if i != istart:
                istart = i
            i = iend
            while y[i - 1] < yv and i >= ishift:
                i -= 1
            if i != iend:
                iend = i
        npts = iend - istart + 1
        np1 = ishift - istart
        np2 = iend - ishift
        if np1 - np2 < -1:
            istart -= abs(np1 - np2) // 2
            iend -= abs(np1 - np2) // 2
        elif np1 - np2 > 1:
            istart += abs(np1 - np2) // 2
            iend += abs(np1 - np2) // 2
        if istart < x1:
            np1 = int(f32(x1 - f32(istart)))
            istart = int(x1)
            iend += np1
        if iend > x2:
            np1 = int(f32(f32(iend) - x2))
            iend = int(x2)
            istart -= np1
        npts = iend - istart + 1
        return istart, iend, ishift, npts

    # ---------------------------------------------------------------- the fits

    def fit(self, ledge: int, redge: int, npts: int, ishift: int):
        """rv_fit: (shift, sigma)."""
        self.fitdone = False
        self.errcode = OK
        x, y = self.wrkx, self.wrky
        if ledge < self.wincenter - self.window or redge > self.wincenter + self.window:
            self.comment("WARNING: Some points in fit are outside window bounds.")
        self.ishift, self.istart, self.iend = ishift, ledge, redge
        sigma = f32(0.0)
        if self.fitfunc == GAUSSIAN:
            c, sigma, ledge, npts = self.fgauss(ledge, redge, npts, ishift)
            if self.errcode == ERR_FIT:
                return f32(0.0), sigma
            shift = c[1]
            hght = f32(c[0] + c[3]) if self.background is None else \
                f32(c[0] + self.background)
        elif self.fitfunc == PARABOLA:
            c, sigma, ledge = self.fparab(ledge, redge, npts, ishift, sigma)
            shift = f32(-c[1] / f32(f32(2.) * c[2]))
            hght = f32(f32(c[0] + f32(c[1] * shift)) + f32(f32(c[2] * shift) * shift))
            c = list(c) + [f32(0.0)]
        elif self.fitfunc == LORENTZIAN:
            c, sigma, ledge, npts = self.fgauss(ledge, redge, npts, ishift)
            if self.errcode == ERR_FIT:
                return f32(0.0), sigma
            shift = c[1]
            hght = f32(f32(f32(2.0) * c[0]) / c[2])
            if self.background is not None:
                hght = f32(hght + self.background)
        else:  # CENTER1D
            from .center1d import center1d

            seg = y[ledge - 1:ledge - 1 + npts]
            init = f32(getshift(seg))
            peak = center1d(float(init), seg, float(f32(f32(npts) / f32(5.))),
                            "emission", 2.0, 0.0)
            self.height = self.fwhm = None
            self.error = None
            self.r = self.disp = None
            if peak is None:
                self.errcode = ERR_FIT
                return f32(0.0), sigma
            shift = f32(f32(peak) + f32(x[ledge - 1] - f32(1.0)))
            self.fitdone = True
            return shift, sigma
        self.coeff = [f32(v) for v in c[:4]]
        self.fwhm = self.width()
        self.height = hght
        if ledge != self.istart:
            self.istart = ledge
            self.iend = ledge + npts
        self.nfit = npts
        if self.fwhm is not None:
            self.antisym(shift, hght, self.fwhm, y)
        else:
            self.r = None
            self.error = float(sigma) * float(self.deltav) if self.dcflag != -1 \
                else float(sigma)
        self.disp = f32(self.fwhm * self.deltav) \
            if self.dcflag != -1 and self.fwhm is not None else None
        self.binshift = int(x[ishift - 1])
        if self.errcode == OK:
            self.fitdone = True
        return f32(shift), f32(sigma)

    def width(self):
        c = self.coeff
        if self.fitfunc == GAUSSIAN:
            fwhm = f32(math.sqrt(float(c[2])) * float(f32(2.35482)))
            left = f32(c[1] - f32(fwhm / f32(2.)))
            self.fwhm_y = cgauss1d(left, c)
        elif self.fitfunc == LORENTZIAN:
            fwhm = f32(abs(c[2]))
            self.fwhm_y = lorentz(f32(c[1] - f32(fwhm / f32(2.))), c)
        else:
            peak = f32(c[0] - f32(f32(c[1] * c[1]) / f32(f32(4.) * c[2])))
            fwhm = f32(np.sqrt(abs(f32(-peak / f32(f32(2.) * c[2])))))
            shift = f32(-c[1] / f32(f32(2.) * c[2]))
            left = f32(shift - f32(fwhm / f32(2.)))
            self.fwhm_y = f32(f32(c[0] + f32(c[1] * left)) + f32(c[2] * f32(left * left)))
        return fwhm

    def antisym(self, x, h, width, cor) -> None:
        """rv_antisym: Tonry & Davis' sigma_a, R and the velocity error."""
        n = self.ccfnpts
        ix = int(f32(f32(f32(x) + f32(f32(n) / f32(2.) + f32(1))) + f32(0.5)))
        total = f32(0.0)
        for i in range(1, n + 1):
            j = 1 + (2 * (n + ix) - i - 1) % n
            a = f32(cor[i - 1] - cor[j - 1]) if 1 <= j <= n else f32(0.0)
            total = f32(total + f32(a * a))
        sigmaa = f32(np.sqrt(f32(total / f32(2 * n))))
        self.ccfvar = sigmaa
        self.r = f32(float(h) / (SQRTOF2 * float(sigmaa)))
        eps = f32(TWOPI * float(width) / 8.0 / (1.0 + float(self.r)))
        self.error = float(eps) * float(self.deltav) if self.dcflag != -1 else float(eps)

    def init_gcoeffs(self, ledge, redge, npts, ishift):
        x, y = self.wrkx, self.wrky
        seg = y[ledge - 1:ledge - 1 + npts]
        c = [f32(0.0)] * 4
        if self.background is not None:
            c[0] = f32(np.max(seg))
            c[3] = self.background
        else:
            c[0] = f32(np.max(seg))
            c[3] = f32(np.min(seg))
        yh = f32(f32(f32(c[0] - c[3]) / f32(2.)) + c[3])
        c[1] = f32(x[ishift - 1] - f32(0.1))
        left, right = ledge, redge
        while y[left] < yh and left < ishift:
            left += 1
        while y[right - 2] < yh and right > ishift:
            right -= 1
        q = f32(f32(f32(x[right - 1] - x[left - 1]) + f32(1)) / f32(2.35482))
        if self.fitfunc == LORENTZIAN:
            c[2] = max(f32(2.), f32(f32(f32(x[right - 1] - x[left - 1]) + f32(1))
                                     / f32(2.0)))
        else:
            c[2] = max(f32(2.), f32(q * q))
        return c

    def check_converge(self, ledge, redge, width, npts, ishift, oldc, c):
        from .artdata import urand

        y = self.wrky
        frac = f32(f32(urand(self._seed)) / f32(10.0))
        if c[2] <= 0.0 and self.fitfunc == GAUSSIAN:
            if self.background is not None:
                while y[ledge] < self.background and ledge < ishift:
                    ledge += 1
                while y[redge - 2] < self.background and redge > ishift:
                    redge -= 1
                npts = redge - ledge + 1
                if npts < self.minwidth:
                    return ERR_FIT, c, ledge, redge, width, npts
                width = f32(npts)
            c = self.init_gcoeffs(ledge, redge, npts, ishift)
            for i in (1, 2):
                c[i] = f32(c[i] - f32(c[i] * frac))
        if abs(f32(c[1] - oldc)) >= 5 or c[0] <= 0.0:
            c = self.init_gcoeffs(ledge, redge, npts, ishift)
            for i in (1, 2):
                c[i] = f32(c[i] + f32(c[i] * frac))
        return OK, c, ledge, redge, width, npts

    def fgauss(self, ledge, redge, npts, ishift):
        """rv_fgauss with USE_DOUBLE: nlfitd from the real coefficients, again until
        the centre moves less than 1e-4."""
        from .nlfit import NLFitD

        x, y = self.wrkx, self.wrky
        sigmac = [f32(0.0)] * 4
        c = self.init_gcoeffs(ledge, redge, npts, ishift)
        width = f32(npts)
        plist = [0, 1, 2]
        if self.background is None:
            plist.append(3)
        self.nfitpars = nfit = len(plist)
        stack = _Stack(npts, [i + 1 for i in plist])
        j = 1
        oldc2 = c[1]
        self._seed = np.array([1, 0], dtype=np.int64)
        self.ccfvar = self.chisqr = f32(0.0)
        oldc2d = float(c[1])
        dtol = float(f32(self.s.tolerance))
        maxiters = self.s.maxiters
        while j < maxiters:
            if j > 1:
                diff = f32(oldc2 - c[1])
                reset = False
                if diff > 1 and ledge > 1:
                    ledge -= 1
                    reset = True
                elif diff < -1 and ledge + npts < self.ccfnpts:
                    ledge += 1
                    reset = True
                if reset:
                    m = f32(np.max(y[ledge - 1:ledge - 1 + npts]))
                    c[0] = f32(m - self.background) if self.background is not None else m
                _, c, ledge, redge, width, npts = self.check_converge(
                    ledge, redge, width, npts, ishift, oldc2, c)
            if self.fitfunc == LORENTZIAN:
                c, sigmac, j, oldc2, done = self._lorentz_step(c, ledge, npts, width,
                                                               plist, j, oldc2)
                if done:
                    break
                j += 1
                continue
            stack.weights(np.array([fit_weight(abs(f32(c[1] - v)), width, self.weights)
                                    for v in x[ledge - 1:ledge - 1 + npts]], f32))
            xs, ys, w, plist = stack.load(x[ledge - 1:ledge - 1 + npts],
                                          y[ledge - 1:ledge - 1 + npts], nfit)
            nl = NLFitD(d_cgauss1d, d_cdgauss1d, [float(v) for v in c], plist, dtol,
                        maxiters)
            nl.fit(xs, ys, w)
            fitd = stack.fit(nl.vector(xs))
            cd = nl.param
            var, chi, sig = nl.statistics(stack.ycf(), fitd, stack.wd())
            c = [f32(v) for v in cd]
            sigmac = [f32(v) for v in sig]
            self.ccfvar, self.chisqr = f32(var), f32(chi)
            if j == 1:
                oldc2d = cd[1]
            elif abs(cd[1] - oldc2d) < float(f32(0.0001)):
                break
            else:
                oldc2d = cd[1]
            j += 1
        if j >= maxiters or c[0] < 0.0 or \
                ((c[2] < 0.0 or c[2] > 1.0e4) and self.fitfunc == GAUSSIAN):
            self.errcode = ERR_FIT
            return [f32(0.0)] * 4, f32(0.0), ledge, npts
        self.niter = j
        self.nfit = int(width)
        sigma = f32(abs(sigmac[1]))
        self.ecoeff = list(sigmac[:self.nfitpars]) + list(self.ecoeff[self.nfitpars:])
        if self.background is not None:
            self.ecoeff[3] = f32(0.0)
        return c, sigma, ledge, npts

    def _lorentz_step(self, c, ledge, npts, width, plist, j, oldc2):
        """One pass of rv_fgauss' REAL branch, with lorentz and dlorentz. IRAF
        2.18 sets USE_DOUBLE and gives the double branch no Lorentzian, so its
        fxcor dies there (segmentation violation); harwood takes the branch the
        code keeps for it."""
        from .nlfit import NLFit

        x, y = self.wrkx, self.wrky
        xs = x[ledge - 1:ledge - 1 + npts]
        ys = y[ledge - 1:ledge - 1 + npts]
        w = np.array([fit_weight(abs(f32(c[1] - v)), width, self.weights) for v in xs],
                     f32)
        nl = NLFit(lorentz, dlorentz, list(c), plist, f32(self.s.tolerance),
                   self.s.maxiters)
        nl.fit(xs, ys, w)
        fit = nl.vector(xs)
        c = [f32(v) for v in nl.param]
        var, chi, err = nl.statistics(ys, fit, nl.w)
        self.ccfvar, self.chisqr = f32(var), f32(chi)
        sigmac = [f32(v) for v in err] + [f32(0.0)] * (4 - len(err))
        if j == 1:
            return c, sigmac, j, c[1], False
        if abs(f32(c[1] - oldc2)) < f32(0.0001):
            return c, sigmac, j, oldc2, True
        return c, sigmac, j, c[1], False

    def fparab(self, ledge, redge, npts, ishift, sigma):
        """rv_fparab: nlfitr of a parabola, again until the centre settles."""
        from .nlfit import NLFit

        x, y = self.wrkx, self.wrky
        il = ishift - 1
        px = [f32(v) for v in x[il - 1:il + 2]]
        py = [f32(v) for v in y[il - 1:il + 2]]
        c = parab(px, py)
        ce = [f32(0.0)] * 3
        j = 1
        oldcenter = f32(0.0)
        center = f32(x[ishift - 1])
        width = f32(npts)
        maxiters = self.s.maxiters
        while j < maxiters:
            if j > 1 and c[2] != 0.0:
                center = f32(abs(f32(-c[1] / f32(f32(2.) * c[2]))))
                diff = f32(oldcenter - center)
                if diff > 1 and ledge > 1:
                    ledge -= 1
                elif diff < -1 and ledge + npts < self.ccfnpts:
                    ledge += 1
            xs = x[ledge - 1:ledge - 1 + npts]
            ys = y[ledge - 1:ledge - 1 + npts]
            w = np.array([fit_weight(abs(f32(center - v)), width, self.weights)
                          for v in xs], f32)
            nl = NLFit(polyfit, dpolyfit, c, [0, 1, 2], f32(self.s.tolerance), maxiters)
            nl.fit(xs, ys, w)
            fitv = nl.vector(xs)
            c = [f32(v) for v in nl.param]
            var, chi, err = nl.statistics(ys, fitv, nl.w)
            ce = [f32(v) for v in err]
            self.ccfvar, self.chisqr = f32(var), f32(chi)
            if c[2] != 0.0:
                center = f32(abs(f32(-c[1] / f32(f32(2.) * c[2]))))
            if j == 1:
                oldcenter = center
            elif abs(f32(center - oldcenter)) < f32(0.001):
                break
            else:
                oldcenter = center
            j += 1
        self.niter = j
        self.nfit = nint(width)
        self.nfitpars = 3
        if ce[2] != 0.0:
            sigma = f32(abs(f32(-ce[1] / f32(f32(2.) * ce[2]))))
        self.ecoeff = ce + [self.ecoeff[3]]
        return c, sigma, ledge

    # ---------------------------------------------------------------- velocities

    def gposinfo(self, header, is_obj: bool) -> int:
        """rv_gposinfo, into self.pos. The variables it fills are rv_rvcorrect's
        and its own locals, which f2c makes static: whatever a header lacks keeps
        the value the previous image left (an EPOCH, a date, the midpoint, the
        exposure time), as in IRAF. A date with no time is INDEF, and a UTMIDDLE
        with no T is then "before" it: the date moves a day on, IRAF's slip."""
        from .rvsao import Header

        h = Header(header)
        kw = self.kw
        pos = self.pos
        code = OK
        where = "object" if is_obj else "temp"
        time_ = 0.0

        def parse_date(key):
            nonlocal time_
            text = h.string(key)
            if text is None:
                self.comment(f"ERROR: Error getting '%s' from {where} image header.",
                             key)
                return ERR_RVCOR
            got = _dtm_decode(text)
            if got is None:
                self.comment("ERROR: Error parsing date keyword.")
                return ERR_RVCOR
            pos["year"], pos["month"], pos["day"], tm, self._flags = got
            time_ = INDEFD if tm is None else tm
            return OK

        def timed(key):
            text = h.string(key)
            if text is None:
                self.comment(f"ERROR: Error getting '%s' from {where} image header.",
                             key)
                return ERR_RVCOR, INDEFD
            if ":" not in text and "." not in text:
                self.comment(f"ERROR: Invalid time string '%s' from {where} header.",
                             key)
                return ERR_RVCOR, INDEFD
            if "T" in text:
                got = _hms(text)
                return OK, got
            value = _ctod(text)
            return OK, INDEFD if value is None else value

        if parse_date(kw["date_obs"]) == ERR_RVCOR:
            code = ERR_RVCOR
        st, pos["ra"] = timed(kw["ra"])
        if st == ERR_RVCOR:
            code = ERR_RVCOR
        st, pos["dec"] = timed(kw["dec"])
        if st == ERR_RVCOR:
            code = ERR_RVCOR
        ep = _getd(h, kw["epoch"])
        if ep is None:
            self.comment("ERROR: Missing EPOCH keyword.")
            code = ERR_RVCOR
        else:
            pos["ep"] = ep
        ut_start = time_
        if h.string(kw["utmiddle"]) is not None:
            buf = h.string(kw["utmiddle"])
            idx = "T" in buf
            if idx:
                if parse_date(kw["utmiddle"]) == ERR_RVCOR:
                    code = ERR_RVCOR
                pos["ut"] = time_
            if not idx or code == ERR_RVCOR:
                ut = _getd(h, kw["utmiddle"])
                if ut is None:
                    st, ut_start = timed(kw["ut"])
                    if st == ERR_RVCOR:
                        code = ERR_RVCOR
                    exp = _getd(h, kw["exptime"])
                    if exp is None:
                        self.comment("ERROR: Missing exposure time keyword.")
                        code = ERR_RVCOR
                    else:
                        self._int_time = exp
                    ut = ut_start + (self._int_time / 3600.0) / 2.0
                pos["ut"] = ut
                self._ut_mid = ut
        else:
            if self._flags != TF_OLDFITS and time_ != INDEFD:
                ut_start = time_
            elif h.string(kw["ut"]) is not None:
                st, ut_start = timed(kw["ut"])
                if st == ERR_RVCOR:
                    code = ERR_RVCOR
                    ut_start = 0.0
            else:
                self.comment("ERROR: Missing time keyword.")
                ut_start = 0.0
            exp = _getd(h, kw["exptime"])
            if exp is None:
                self.comment("ERROR: Missing exposure time keyword.")
                code = ERR_RVCOR
                self._int_time = 0.0
            else:
                self._int_time = exp
            pos["ut"] = ut_start + (self._int_time / 3600.0) / 2.0
            self._ut_mid = pos["ut"]
        if pos["ut"] > 24.0:
            self._incr_date()
            pos["ut"] = pos["ut"] - 24
        if self._ut_mid < ut_start:
            self._incr_date()
        return code

    def _incr_date(self) -> None:
        """rv_incr_date. Its table is DATA: once a leap year has made February 29
        days long, it stays so for the rest of the run, as in IRAF."""
        pos = self.pos
        if pos["year"] % 4 == 0:
            self._days[1] = 29
        pos["day"] += 1
        if pos["day"] > self._days[pos["month"] - 1]:
            pos["day"] = 1
            pos["month"] += 1
        if pos["month"] > 12:
            pos["month"] = 1
            pos["year"] += 1

    def corr(self, header):
        """rv_corr: (jd, hjd, vrot, vbary, vorb). obsimopen: the image's OBSERVAT,
        or else the observatory open now -- which an earlier image's OBSERVAT may
        have changed; latitude, longitude and altitude rounded to reals."""
        from . import asttools, rvcorrect
        from . import observatory as obsmod
        from .rvsao import Header

        code = (Header(header).string("OBSERVAT") or "").strip()
        if code and code != self.obsname:
            found = obsmod.find(code)
            if found is not None:
                self.site, self.obsname = found, code
        site = self.site
        lat = float(f32(site.latitude))
        lon = float(f32(site.longitude))
        alt = float(f32(site.altitude))
        p = self.pos
        epoch = asttools.date_to_epoch(p["year"], p["month"], p["day"], p["ut"])
        ra_obs, dec_obs = asttools.precess(p["ra"], p["dec"], p["ep"], epoch)
        hjd = asttools.jd_to_hjd(ra_obs, dec_obs, asttools.julday(epoch))[0]
        vbary = rvcorrect.vbary(ra_obs, dec_obs, epoch)
        vrot = rvcorrect.vrotate(ra_obs, dec_obs, epoch, lat, lon, alt)
        vorb = rvcorrect.vorbit(ra_obs, dec_obs, epoch)
        jd = asttools.julday(epoch)
        return jd, hjd, vrot, vbary, vorb

    def rvcorrect(self, shift) -> int:
        """rv_rvcorrect. When the object's header fails, VOBS is new but VHELIO,
        HJD and MJD are what the previous spectrum left (0 at the start), as IRAF
        prints them."""
        dshift = float(f32(shift))
        dwpc = float(self.rwpc)
        if self.dcflag == -1 or self.pixcorr:
            self.vobs = self.vcor = None
            self.vrel = None
            self.hjd = self.mjd_obs = None
            return OK
        tv = self.tempvel[self.tempnum - 1]
        if tv is None:
            known = 0.0
            self.comment("WARNING: Using template velocity of 0 km/s.")
        else:
            known = float(tv)
        rhead = self.images.open(self.rimage).header
        if self.gposinfo(rhead, False) != OK:
            self.vrel = f32(self.shift2vel(shift))
            self.printz = 1 if abs(float(self.vrel) / C) >= self.s.z_threshold else 0
            self.vobs = self.vcor = None
            self.hjd = self.mjd_obs = None
            return ERR_RVCOR
        _, _, vrot, vbary, vorb = self.corr(rhead)
        ref_rvobs = known - (vrot + vbary + vorb)
        self.vrel = f32(self.shift2vel(shift))
        self.vobs = ((1 + ref_rvobs / C) * (10 ** (dwpc * dshift)) - 1) * C
        if self.printz == -1:
            self.printz = 1 if abs(float(self.vrel) / C) >= self.s.z_threshold else 0
        ohead = self.images.open(self.image).header
        if self.gposinfo(ohead, True) == ERR_RVCOR:
            return ERR_RVCOR
        jd, hjd, vrot, vbary, vorb = self.corr(ohead)
        self.vcor = self.vobs + (vrot + vbary + vorb)
        self.hjd = hjd
        self.mjd_obs = jd - 2400000.5
        return OK

    # ---------------------------------------------------------------- writing

    def tc(self, tnum: int) -> str:
        if tnum <= 26:
            return " " + chr(ord("A") + tnum - 1)
        return chr(ord("A") + (tnum - 1) // 26 - 1) + chr(ord("A") + (tnum - 1) % 26)

    def codes(self) -> str:
        letters = {OBJ_ONLY: "O", TEMP_ONLY: "T", BOTH: "B", NONE: "N"}
        rb = {RB_OBJ: "O", RB_TEMP: "T", RB_SMALL: "S", RB_BIG: "L"}
        return (letters[self.continuum] + letters[self.filter] + rb[self.rebin] + "/"
                + FUNCS[self.fitfunc - 1][:3])

    def sparam(self, key: str, value: str, units: str) -> str:
        return fprintf("#K%4t%-10.10s%14t = %17t%-30.30s%48t%-10.10s\n", key.upper(),
                       value, units)

    def param(self) -> str:
        import time

        if self.now is None:
            now = time.localtime()
            date, clock = time.strftime("%Y-%m-%d", now), time.strftime("%H:%M:%S", now)
        else:
            date, clock = self.now
        return "".join([self.sparam("IRAF", self.version, "version"),
                        self.sparam("USER", self.user, "name"),
                        self.sparam("HOST", self.host, "computer"),
                        self.sparam("DATE", date, "yyyy-mm-dd"),
                        self.sparam("TIME", clock, "hh:mm:ss"),
                        self.sparam("PACKAGE", "rv", "name"),
                        self.sparam("TASK", "fxcor", "name")])

    def tempcodes(self) -> str:
        out = "# \n"
        for i, name in enumerate(self.templates, 1):
            title = self.imtitle(name)
            im = name if len(name) <= 30 else name[len(name) - 30:][:30]
            vel = self.tempvel[i - 1] if i - 1 < len(self.tempvel) else None
            out += fprintf("#T %s '%.2s' -- %s = '%.40s'%78t\\*\n#%21t%s = '%.30s'"
                           "%64t%s = %.2f", "Template", self.tc(i), "Object", title,
                           "Image ", im, "Vhelio", vel) + "\n"
        return out + "# \n"

    def prdeltav(self) -> str:
        return fprintf("#  Velocity Dispersion = %-.2f Km/sec/pixel     ", self.deltav) + \
            fprintf("Rebinned WPC = %-.6g\n", self.owpc if self.dcflag != -1 else None)

    def hdr(self) -> str:
        if self.printz == ERR:
            self.printz = 0
        if self.verbose in (OF_SHORT, OF_STXTONLY):
            if self.printz == 0 or self.printz == -1:
                return (fprintf("#N OBJECT%13tIMAGE%24tREF%29tHJD%40tAP%44tSHIFT%53tFWHM"
                                "%62tVHELIO%72tVERR\n")
                        + fprintf("#U name%13timage%29tdays%44tpixel%53t    %62tkm/s"
                                  "%72tkm/s\n") + "# \n")
            return (fprintf("#N OBJECT%13tIMAGE%24tREF%28tHJD%40tAP%44tSHIFT%53tFWHM"
                            "%62tZHELIO%72tVERR\n")
                    + fprintf("#U name%13timage%28tdays%44tpixel%53t    %62tz%72tkm/s\n")
                    + "# \n")
        if self.printz != 1:
            return (fprintf("#N%4tOBJECT%18tIMAGE%28tREF%34tHJD%44tAP%50tCODES%60tSHIFT"
                            "%68tHGHT%73tFWHM%81tTDR%88tVOBS%98tVREL%109tVHELIO%120tVERR\n")
                    + fprintf("#U%4tname%18timage%34tdays%50tcfr/fun%60tpixel%73t    "
                              "%88tkm/s%98tkm/s%109tkm/s%120tkm/s\n") + "#\n")
        return (fprintf("#N%4tOBJECT%18tIMAGE%28tREF%34tHJD%44tAP%50tCODES%60tSHIFT"
                        "%68tHGHT%73tFWHM%81tTDR%88tZOBS%98tZREL%109tZHELIO%120tVERR\n")
                + fprintf("#U%4tname%18timage%34tdays%50tcfr/fun%60tpixel%73t    "
                          "%88tz%98tz%109tz%120tkm/s\n") + "#\n")

    def _hjd(self):
        if self.vcor is not None and self.errcode == OK and self.hjd is not None \
                and self.hjd > 0.0:
            return math.fmod(self.hjd, 10000.0)
        return None

    def _z(self, v):
        return None if v is None else float(v) / C

    def write_short(self) -> str:
        if self.printz == ERR:
            self.printz = 0
        out = ""
        if self._wpc_short is None:
            self._wpc_short = self.owpc
        elif self._wpc_short != self.owpc:
            out += self.prdeltav()
            self._wpc_short = self.owpc
        z = self.printz == 1
        fmt = ("%-11.11s%13t%-10.10s%24t%.2s%28t%-10.5f%40t%-3d%44t%-7.3f%53t%-7.2f"
               "%62t%-7.6f%72t%-7.3f\n") if z else \
            ("%-11.11s%13t%-10.10s%24t%.2s%29t%-10.5f%40t%-3d%44t%-7.3f%53t%-7.2f"
             "%62t%-9.4f%72t%-7.3f\n")
        if self.errcode == OK:
            disp = self.disp if self.disp is not None else self.fwhm
            vel = self._z(self.vcor) if z else self.vcor
            rest = (self.shift, disp, vel, self.error)
        else:
            rest = (None, None, None, None)
        return out + fprintf(fmt, self.objname, self.image, self.tc(self.tempnum),
                             self._hjd(), self.apnum, *rest)

    def write_long(self) -> str:
        if self.printz == ERR:
            self.printz = 0
        out = ""
        if self._wpc_long is None:
            self._wpc_long = self.owpc
        elif self._wpc_long != self.owpc:
            out += self.prdeltav()
            self._wpc_long = self.owpc
        z = self.printz == 1
        fmt = ("%-15.15s  %-10s %.2s  %-11.5f %-3d  %-7.7s   %-7.3f %-4.2f %-7.2f %-6.2f "
               "%-7.6f    %-7.6f     %-7.6f    %-7.3f\n") if z else \
            ("%-15.15s  %-10s %.2s  %-11.5f %-3d  %-7.7s   %-7.3f %-4.2f %-7.2f %-6.2f "
             "%-9.4f %-9.4f  %-9.4f  %-7.3f\n")
        if self.errcode == OK:
            disp = self.disp if self.disp is not None else self.fwhm
            if z:
                vels = (self._z(self.vobs), self._z(self.vrel), self._z(self.vcor))
            else:
                vels = (self.vobs, self.vrel, self.vcor)
            rest = (self.shift, self.height, disp, self.r, *vels, self.error)
        else:
            rest = (None,) * 8
        return out + fprintf(fmt, self.objname, self.image, self.tc(self.tempnum),
                             self._hjd(), self.apnum, self.codes(), *rest)

    def mean_resid(self) -> None:
        if not self.fitdone:
            return
        n = self.iend - self.istart + 1
        x = f32(self.wrkx[self.istart - 1])
        total = 0.0
        sumsq = 0.0
        for i in range(1, n + 1):
            if self.fitfunc == GAUSSIAN:
                yv = cgauss1d(x, self.coeff)
            elif self.fitfunc == LORENTZIAN:
                yv = lorentz(x, self.coeff)
            elif self.fitfunc == PARABOLA:
                yv = polyfit(x, self.coeff[:3])
            else:
                yv = f32(0.0)
            k = i + self.istart - 2
            res = f32(self.wrky[k] - yv) if k < self.wrky.size else f32(-yv)
            total += float(res)
            sumsq += float(res) ** 2
            x = f32(x + f32(1.))
        if n == 1:
            self.mresid, self.sresid = f32(total), None
        elif n > 1:
            self.mresid = f32(total / n)
            temp = (sumsq - (total / n) * total) / (n - 1)
            self.sresid = f32(0.0) if temp < 0 else f32(math.sqrt(temp))

    def wrt_fit(self) -> str:
        s = self.s
        orange = self.osample.text(self.dcflag, self.pixcorr)
        rrange = self.rsample.text(self.dcflag, self.pixcorr)
        func = FUNCS[self.fitfunc - 1]
        out = fprintf("\n%14t%s\n\t   %s\n\n",
                      "Description of Fit to CCF Peak and Cross-Correlation", self.sysid)
        out += fprintf("Obj  = `%24s[%.4d]'%40tstar = `%.24s'\n", self.image, self.apnum,
                       self.objname)
        out += fprintf("Temp = `%24s[%.4d]'%40tstar = `%.24s'\n", self.rimage, self.apnum,
                       self.tempname)
        out += fprintf("Deltav = %.3f Km/sec%40tTempvel = %.3f Km/sec\n\n", self.deltav,
                       self.tempvel[self.tempnum - 1])
        out += "Fit Parameters:\n"
        out += fprintf("%10tFunction = `%s'%46tWidth = %g\n", func, self.fitwidth)
        out += fprintf("%12tHeight = %g%43tMinwidth = %g\n", self.fithght, self.minwidth)
        out += fprintf("%14tPeak = %g%43tMaxwidth = %g\n", "yes" if self.peak else "no",
                       self.maxwidth)
        out += fprintf("%11tWeights = %b%41tBackground = %g\n",
                       "YES" if self.weights != 0 else "NO", self.background)
        win = None if self.winpar is None else str(int(self.winpar))
        out += fprintf("%9tWincenter = %g%45tWindow = %d\n", self.wincenpar, win)
        out += fprintf("\n\tNumber of points fit = %d\n", self.nfit)
        if self.fitfunc not in (SINC, CENTER1D):
            out += fprintf("\tNumber of iterations = %d\n", self.niter)
            out += fprintf("\tNumber of coeffs fit = 1 - %d\n", self.nfitpars)
            out += fprintf("\tChi Squared of fit = %.4g\n", self.chisqr)
            out += "\tFit Coefficients:\n"
            out += self.wrt_coeffs()
        self.mean_resid()
        out += fprintf("\n\tMean Residual = %f\n\tSigma of Residuals = %f\n", self.mresid,
                       self.sresid)
        out += fprintf("\tMaximum of cross-correlation is in bin = %d.\n", self.binshift)
        out += fprintf("\tVariance of cross-correlation = %g\n", self.ccfvar)
        out += fprintf("\tHJD of observation = %.5f %50tMJD = %.5f\n",
                       None if self.dcflag == -1 else self.hjd,
                       None if self.dcflag == -1 else self.mjd_obs)
        out += fprintf("\tObject sample used in correlation = `%s'\n", orange)
        out += fprintf("\tTemplate sample used in correlation = `%s'\n", rrange)
        out += fprintf("\tTonry&Davis R value = %g\n\n", self.r)
        out += "Velocity Results:\n"
        out += fprintf("\tShift of peak = %.4f pixels\n", self.shift)
        out += fprintf("\tCorrelation height = %.3f\n", self.height)
        fk = None if (self.dcflag == -1 or self.fwhm is None) else \
            f32(self.fwhm * self.deltav)
        out += fprintf("\tFWHM of peak = %g Km/sec\t(=%g pixels)\n\n", fk, self.fwhm)
        out += fprintf("\tVelocity computed from shift = %.4f Km/sec\n", self.vrel)
        out += fprintf("\tObserved velocity = %.4f Km/sec\n", self.vobs)
        out += fprintf("\tHeliocentric velocity = %.4f +/- %.3f Km/sec\n", self.vcor,
                       self.error if self.dcflag != -1 else None)
        out += "\nComments:\n"
        if self.errcomments is not None:
            out += self.errcomments + "\n"
        out += "\n"
        del s
        return out

    def wrt_coeffs(self) -> str:
        c, e = self.coeff, self.ecoeff
        if self.fitfunc in (GAUSSIAN, LORENTZIAN):
            out = fprintf("\t\tc[1] = %8.4f  +/- %6.4f%65t# Amplitude\n", c[0], e[0])
            out += fprintf("\t\tc[2] = %8.4f  +/- %6.4f%65t# Center\n", c[1], e[1])
            out += fprintf("\t\tc[3] = %8.4f  +/- %6.4f%65t# Sigma^2\n"
                           if self.fitfunc == GAUSSIAN else
                           "\t\tc[3] = %8.4f  +/- %6.4f%65t# FWHM\n", c[2], e[2])
            if self.background is None:
                out += fprintf("\t\tc[4] = %8.4f  +/- %6.4f%65t# Background\n", c[3], e[3])
            else:
                out += fprintf("\t\tc[4] = %8.4f  (fixed)%65t# Background\n",
                               self.background)
            return out
        out = ""
        for i in range(3):
            out += fprintf(f"\t\tc[{i + 1}] = %8.4f  +/- %6.4f\n", c[i], e[i])
        return out

    def imupdate(self) -> None:
        """rv_imupdate: HJD, MJD-OBS, VOBS and VHELIO into the object's header, as
        imaddd/imputd write them (an INDEF as INDEF); not into a 2-D image."""
        from .rvsao import HeaderUpdate, number_card

        img = self.images.open(self.image)
        shape = np.shape(img.data)
        if len(shape) > 1 and shape[-2] > 1:
            self.comment("WARNING: Cannot currently update a two-dimensional image.")
            return
        path = self.images.path(self.image)
        values = ((self.kw["hjd"], self.hjd), (self.kw["mjd_obs"], self.mjd_obs),
                  (self.kw["vobs"], self.vobs), (self.kw["vhelio"], self.vcor))
        try:
            head = HeaderUpdate(str(path))
            for key, value in values:
                head.put(f"{key:<8}= {'INDEF':>20}".ljust(80) if value is None
                         else number_card(key, float(value)))
            head.close()
        except OSError:
            self.comment(" ERROR: Error updating image header.")
            return
        self.updated.append(str(path))
        self.images.forget(self.image)

    # ---------------------------------------------------------------- the run

    def get_spec(self, name: str, type_: int) -> int:
        return self.getim(name, type_)

    def next_ap(self) -> int:
        apnum = self.curapnum
        if apnum + 1 > self.numaps:
            self.errmsg("At end of object aperture list.")
            return OK
        self.curapnum += 1
        self.apnum = self.aplist[self.curapnum - 1]
        if self.getim(self.image, OBJECT_SPECTRUM) == ERR_READ:
            self.apnum = self.oapnum = self.aplist[apnum - 1]
            return ERR_READ
        self.coeff = [f32(0.0)] * 4
        self.fitdone = False
        img = self.images.open(self.rimage)
        if img.smw.ldim > 1 and img.smw.llen[1] > 1:
            if apnum + 1 > self.numaps:
                self.errmsg("At end of template aperture list.")
            elif self.getim(self.rimage, REFER_SPECTRUM) == ERR_READ:
                return ERR_READ
        return OK

    def next_spec(self) -> int:
        if self.imnum + 1 <= self.nobjs:
            self.imnum += 1
            if self.apnum_range(self.apparam) != OK:
                return ERR_READ
            if self.getim(self.objects[self.imnum - 1], OBJECT_SPECTRUM) == ERR_READ:
                return ERR_READ
            self.fitdone = False
            self.coeff = [f32(0.0)] * 4
        else:
            self.errmsg("At end of input list.")
        return OK

    def load_template(self, i: int) -> None:
        self.tempnum = i
        if self.getim(self.templates[i - 1], REFER_SPECTRUM) == ERR_READ:
            raise FxcorError("Error reading next template.")
        self.tempcode = i

    def record(self) -> None:
        self.rimage_title = self.imtitle(self.rimage)
        self.tempname = self.rimage_title
        ok = self.errcode == OK

        def num(v):
            return None if v is None or not ok else float(v)

        self.results.append({
            "object": self.image, "template": self.rimage, "aperture": self.apnum,
            "shift": num(self.shift), "height": num(self.height),
            "fwhm": num(self.disp if self.disp is not None else self.fwhm),
            "r": num(self.r), "vobs": num(self.vobs), "vrel": num(self.vrel),
            "vhelio": num(self.vcor), "verr": num(self.error),
            "hjd": None if self._hjd() is None else float(self.hjd),
            "comments": [c.strip() for c in (self.errcomments or "").split("\n")
                         if c.strip()]})
        if self.verbose in (OF_SHORT, OF_STXTONLY):
            if self.txt is not None:
                self.txt.append(self.write_short())
        else:
            if self.log is not None:
                self.log.append(self.wrt_fit() + "\f")
            if self.txt is not None:
                self.txt.append(self.write_long())
        if self.s.imupdate:
            self.imupdate()

    def batch(self) -> None:
        """rv_batch."""
        init_hdr = True
        self.apnum = self.aplist[0]
        while True:
            for apcount in range(1, self.numaps + 1):
                if self.continuum in (OBJ_ONLY, BOTH) and not self.objcont:
                    self.do_continuum(OBJECT_SPECTRUM)
                self.apnum = self.aplist[apcount - 1]
                for tcount in range(1, self.ntemps + 1):
                    self.tempnum = tcount
                    if self.data_check() != OK:
                        break
                    self.errcomments = None
                    if self.continuum in (TEMP_ONLY, BOTH) and not self.refcont:
                        self.do_continuum(REFER_SPECTRUM)
                    self.batch_xcor()
                    if init_hdr:
                        if self.txt is not None:
                            self.txt.append(self.param() + self.tempcodes()
                                            + self.prdeltav() + "# \n" + self.hdr())
                        init_hdr = False
                    self.record()
                    if tcount + 1 <= self.ntemps:
                        self.load_template(tcount + 1)
                if apcount < self.numaps:
                    self.next_ap()
                if self.ntemps == 1 or self.numaps == 1:
                    continue
                self.load_template(1)
            self.curapnum = 1
            self.apnum = self.aplist[0]
            if self.imnum + 1 <= self.nobjs:
                if self.next_spec() != OK:
                    self.errmsg("Error reading next object image.")
                    break
            else:
                break
            self.load_template(1)

    def run(self, objects: list[str], templates: list[str]) -> None:
        """t_fxcor."""
        if not objects:
            self.errmsg("No input object images in list.")
            return
        self.clpars(objects, templates)
        if self.code == ERR_READ:
            return
        self.tempnum = 1
        self.oapnum = self.rapnum = self.apnum
        if self.getim(objects[0], OBJECT_SPECTRUM) == ERR_READ:
            return
        if self.read_template_list() == ERR_READ:
            return
        self.batch()


class _Stack:
    """rv_fgauss' work arrays as salloc lays them on the SPP stack -- w and fit
    (reals), list (ints), wd, xcfd, ycfd and fitd (doubles), each start aligned to
    16 bytes past one spare char -- sized for the window the fit began with.
    rv_check_converge may widen the window and the loop then runs past them: the
    weights land in the abscissae and IRAF's fit sees what is there. Kept so, for
    the same numbers."""

    def __init__(self, npts: int, plist: list[int]) -> None:
        def stride(n, size):
            return -(-(n * size + 1) // 8) * 8 * 2

        self.n0 = npts
        self.ow = 0
        self.ofit = self.ow + stride(npts, 2)
        self.olist = self.ofit + stride(npts, 2)
        self.owd = self.olist + stride(4, 4)
        self.oxd = self.owd + stride(npts, 4)
        self.oyd = self.oxd + stride(npts, 4)
        self.ofd = self.oyd + stride(npts, 4)
        self.mem = bytearray(self.ofd + stride(npts, 4) + 65536)
        self.list = self._view(self.olist, np.int64)
        self.list[:len(plist)] = plist
        self.npts = npts

    def _view(self, offset: int, dtype):
        return np.frombuffer(self.mem, dtype, offset=offset)

    def weights(self, w: np.ndarray) -> None:
        self.npts = n = w.size
        self._view(self.ow, np.float32)[:n] = w

    def load(self, x, y, nfit):
        n = self.npts
        w = self._view(self.ow, np.float32)[:n].astype(np.float64)
        self._view(self.owd, np.float64)[:n] = w
        self._view(self.oxd, np.float64)[:n] = np.asarray(x, np.float64)
        self._view(self.oyd, np.float64)[:n] = np.asarray(y, np.float64)
        plist = [int(v) - 1 for v in self.list[:nfit]]
        return ([float(v) for v in self._view(self.oxd, np.float64)[:n]],
                [float(v) for v in self._view(self.oyd, np.float64)[:n]],
                [float(v) for v in self._view(self.owd, np.float64)[:n]], plist)

    def fit(self, values):
        n = self.npts
        self._view(self.ofd, np.float64)[:n] = np.asarray(values, np.float64)
        return [float(v) for v in self._view(self.ofd, np.float64)[:n]]

    def ycf(self):
        return [float(v) for v in self._view(self.oyd, np.float64)[:self.npts]]

    def wd(self):
        return [float(v) for v in self._view(self.owd, np.float64)[:self.npts]]


def _dtm_decode(text: str):
    """dtm_decode: (year, month, day, hours or None, flags), or None."""
    from .rvcorrect import dtm_decode

    got = dtm_decode(text)
    if got is None:
        return None
    flags = TF_OLDFITS if re.match(r"\s*\d\d/", str(text)) else 0
    return (*got, flags)


def _getd(h, key) -> float | None:
    """imgetd: the keyword's number, None when absent or not a number."""
    text = h.string(key)
    return None if text is None else _ctod(text)


def _hms(text: str) -> float:
    """dtm_decode_hms's hours of a date with a time."""
    got = _dtm_decode(text)
    return got[3] if got and got[3] is not None else 0.0
