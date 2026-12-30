"""Spectra made to order: mk1dspec, mk2dspec and mkechelle.

From iraf-community 2.18's noao/artdata/t_mk1dspec.x, t_mk2dspec.x and t_mkechelle.x.
The one-dimensional spectra are in double precision and the others in single, with the
elementary functions in double, as the compiled IRAF has them; so the pixels come out
the same.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .artdata import PI, RADIAN, nint, urand
from .asi import Interpolant
from .fitprofs import voigt
from .iraffmt import g as _g
from .jit import jit

f32, f64 = np.float32, np.float64
INDEF = f32(1.6e38)
GAUSS, LORENTZ, VOIGT = 1, 2, 3
PROFILES = {"gaussian": GAUSS, "lorentzian": LORENTZ, "voigt": VOIGT}
#: IRAF's constants are single, and stay so in double expressions.
_C2 = float(f32(1.4388))
_ANGSTROM = float(f32(1.0e-8))
_LIGHT = float(f32(299792.5))


def redshift(rv: float, is_z: bool, single: bool = False) -> float:
    """1 + z, from z or from km/s, relativistic."""
    if single:
        z = f32(rv)
        if is_z:
            return f32(f32(1) + z)
        z = f32(z / f32(_LIGHT))
        return f32(math.sqrt(float(f32(f32(f32(1) + z) / f32(f32(1) - z)))))
    if is_z:
        return 1 + rv
    z = rv / _LIGHT
    return math.sqrt((1 + z) / (1 - z))


# ---------------------------------------------------------------- one dimension


@dataclass
class Lines:
    """The lines of a spectrum, as they are observed."""

    kinds: list[int] = field(default_factory=list)
    waves: list[float] = field(default_factory=list)
    peaks: list[float] = field(default_factory=list)
    gauss: list[float] = field(default_factory=list)
    lorentz: list[float] = field(default_factory=list)

    def add(self, kind, wave, peak, gfwhm, lfwhm) -> None:
        self.kinds.append(kind)
        self.waves.append(wave)
        self.peaks.append(peak)
        self.gauss.append(gfwhm)
        self.lorentz.append(lfwhm)

    def __len__(self) -> int:
        return len(self.kinds)


def random_lines(n, w0, wpc, nw, z, kind, peak, gfwhm, lfwhm, state) -> Lines:
    """Lines at random, brought back into the spectrum when the redshift takes them out."""
    out = Lines()
    for _ in range(n):
        w = z * (w0 + wpc * (nw - 1) * float(urand(state)))
        x = (w - w0) / wpc / (nw - 1)
        x = x - int(x - 1) if x < 0 else x - int(x)
        w = w0 + wpc * (nw - 1) * x
        out.add(kind, w, peak / z * float(urand(state)), z * gfwhm, z * lfwhm)
    return out


@jit
def _add_line(buf, kind, w, peak, gfwhm, lfwhm, reach, step):
    nw = buf.size
    x = max(1.0, w - reach)
    last = min(float(nw), w + reach)
    if kind == 1:
        scale = -0.36067399382591248 * gfwhm ** 2           # -0.360674, single
        while x <= last:
            buf[int(x - 0.5)] += peak * math.exp((x - w) ** 2 / scale)
            x += step
    elif kind == 2:
        scale = 0.25 * lfwhm ** 2
        while x <= last:
            buf[int(x - 0.5)] += peak / (1 + (x - w) ** 2 / scale)
            x += step
    else:
        scale = 1.6651099920272827 / gfwhm                  # 1.66511, single
        damping = np.float32((lfwhm / 2) * scale)
        peak = peak / np.float64(voigt(np.float32(0), damping)[0])
        while x <= last:
            v = voigt(np.float32((x - w) * scale), damping)[0]
            buf[int(x - 0.5)] += peak * np.float64(v)
            x += step


def _power(w: float, n: int) -> float:
    """pow_di: by repeated squaring."""
    return w * (w * w) if n == 3 else w * ((w * w) * (w * w))


def spectrum(spec, nw, w0, wpc, z, lines: Lines, continuum, slope, temperature, fnu,
             nxsub: int = 10, dynrange: float = 100000.0) -> None:
    """The continuum and its lines added into the first `nw` pixels of `spec`, in double.

    With a black body, IRAF puts the redshift into the step of the wavelengths before it
    takes the slope from it, and a redshifted spectrum gets a slope that has nothing to do
    with the one asked for. Here the slope is per pixel either way."""
    step = float(f32(f32(1) / f32(nxsub)))
    root = float(f32(0.424661)) * math.sqrt(2.0 * math.log(dynrange))
    wings = math.sqrt(0.5 * (dynrange - 1))
    buf = np.zeros(nw)
    for kind, wave, peak, gfwhm, lfwhm in zip(lines.kinds, lines.waves, lines.peaks,
                                              lines.gauss, lines.lorentz, strict=True):
        a, b = gfwhm / abs(wpc), lfwhm / abs(wpc)
        reach = max(root * a, min(20.0, wings) * b)
        _add_line(buf, kind, (wave - w0) / wpc + 1.0, peak * step, a, b, reach, step)
    n = 3 if fnu else 5
    w = dw = scale = 0.0
    if temperature > 0:
        w = w0 * _ANGSTROM
        scale = _power(w, n) * (math.exp(_C2 / (w * temperature)) - 1.0)
        w, dw = w / z, wpc * _ANGSTROM / z
    for i in range(nw):
        x = continuum + slope / wpc * ((w0 + wpc * i) / z - w0)
        if temperature > 0:
            x *= scale / _power(w, n) / (math.exp(_C2 / (w * temperature)) - 1.0)
            w += dw
        spec[i] += max(0.0, x * (1.0 + buf[i])) if x > 0 else buf[i]


# ---------------------------------------------------------------- two dimensions


@dataclass
class Profile:
    """mkprof: exp(-|x|^p) sampled at 201 points, to be integrated between any two."""

    coeff: np.ndarray
    centre: np.float32
    fwhm: np.float32
    flux: np.float32


def profile(name: str) -> Profile:
    """gaussian (p = 2) or slit (p = 10)."""
    p = 2.0 if name == "gaussian" else 10.0
    centre = f32(100)
    scale = f32(float(centre) / math.pow(math.log(200.0), 1 / p))
    fwhm = f32(float(f32(f32(2) * scale)) * math.pow(math.log(2.0), float(f32(1 / p))))
    values = np.array([math.exp(-math.pow(float(f32(abs(f32(i) - centre) / scale)), p))
                       for i in range(201)], f32)
    interpolant = Interpolant("linear", values)
    return Profile(np.asarray(interpolant.coeff, f32), centre, fwhm,
                   f32(interpolant.integral(1.0, 201.0)))


@jit
def _between(c, xa, xb):
    """asigrl of the linear interpolant."""
    f = np.float32
    swap = xa > xb
    if swap:
        xa, xb = xb, xa
    na, nb = int(xa), int(xb)
    da, db = f(xa - f(na)), f(xb - f(nb))
    half = f(0.5)
    if na == nb:
        total = f(f(f(db - da) * c[na])
                  + f(f(half * f(c[na + 1] - c[na])) * f(f(db * db) - f(da * da))))
    else:
        total = f(f(f(f(1) - da) * c[na])
                  + f(f(half * f(c[na + 1] - c[na])) * f(f(1) - f(da * da))))
        for j in range(na + 1, nb):
            total = f(total + f(half * f(c[j + 1] + c[j])))
        total = f(f(total + f(c[nb] * db))
                  + f(f(f(half * f(c[nb + 1] - c[nb])) * db) * db))
    return f(-total) if swap else total


@jit
def _across(data, coeff, pcen, peak, pos, dx, pstart, pend, clip):
    """One line of a spectrum spread over the columns, from pstart to pend."""
    f = np.float32
    one, half = f(1), f(0.5)
    nc = data.size
    k1, k2 = int(f(pstart + half)), int(f(pend + half))
    edge = f(f(k1) + half)
    if clip:
        edge = min(pend, edge)
    x1 = max(one, f(f(f(f(pstart - pos) * dx) + pcen) + one))
    x2 = max(one, f(f(f(f(edge - pos) * dx) + pcen) + one))
    data[k1] = f(data[k1] + f(peak * _between(coeff, x1, x2)))
    for k in range(k1 + 1, k2):
        x1 = x2
        x2 = f(x1 + dx)
        data[k] = f(data[k] + f(peak * _between(coeff, x1, x2)))
    x1 = x2
    x2 = f(f(f(f(pend - pos) * dx) + pcen) + one)
    last = max(k1 + 1, k2) if clip else k2
    if last < nc:
        data[last] = f(data[last] + f(peak * _between(coeff, x1, x2)))


@dataclass
class Model:
    """A spectrum and how it lies on the frame: a line of mk2dspec's models file."""

    spec: np.ndarray
    kind: str
    width: float
    dwidth: float
    pos: float
    dpos: float


@jit
def _across_divided(data, coeff, pcen, peak, pos, pstep, pstart, pend):
    """_across as mk2dspec has it, dividing by the step where mkechelle multiplies."""
    f = np.float32
    one, half = f(1), f(0.5)
    k1, k2 = int(f(pstart + half)), int(f(pend + half))
    x1 = max(one, f(f(f(f(pstart - pos) / pstep) + pcen) + one))
    x2 = max(one, f(f(f(f(f(f(k1) + half) - pos) / pstep) + pcen) + one))
    data[k1] = f(data[k1] + f(peak * _between(coeff, x1, x2)))
    dx = f(one / pstep)
    for k in range(k1 + 1, k2):
        x1 = x2
        x2 = f(x1 + dx)
        data[k] = f(data[k] + f(peak * _between(coeff, x1, x2)))
    x1 = x2
    x2 = f(f(f(f(pend - pos) / pstep) + pcen) + one)
    data[k2] = f(data[k2] + f(peak * _between(coeff, x1, x2)))


def expand(data, models: list[Model]) -> None:
    """The spectra added into `data` ([line, column], single), dispersion along the lines."""
    nl, nc = data.shape
    shapes = {name: profile(name) for name in ("gaussian", "slit")}
    middle = f32(f32(nl) / f32(2))
    held = [(m, shapes[m.kind], f32(f32(m.width) - f32(middle * f32(m.dwidth))),
             f32(f32(f32(m.pos) - f32(1)) - f32(middle * f32(m.dpos)))) for m in models]
    for i in range(1, nl + 1):
        for m, shape, width0, pos0 in held:
            if m.spec.size < i:
                continue
            width = f32(width0 + f32(f32(i) * f32(m.dwidth)))
            pos = f32(pos0 + f32(f32(i) * f32(m.dpos)))
            pstep = f32(width / shape.fwhm)
            reach = f32(shape.centre * pstep)
            pstart = max(f32(-0.5), f32(pos - reach))
            pend = min(f32(f32(nc) - f32(0.51)), f32(pos + reach))
            if pstart >= pend:
                continue
            _across_divided(data[i - 1], shape.coeff, shape.centre,
                            f32(m.spec[i - 1] / shape.flux), pos, pstep, pstart, pend)


# ---------------------------------------------------------------- the echelle


class GratingError(ValueError):
    """The parameters do not make a grating: too few, or impossible together."""


@dataclass
class Grating:
    """A grating by its focal length, grooves, blaze angle, incidence angle, order, and
    the wavelength and dispersion at the blaze. None is what is not given; angles in
    degrees, lengths in pixels once `resolve`d. Order 0 is a prism."""

    f: float | None
    gmm: float | None
    blaze: float | None
    theta: float | None
    order: int | None
    wavelength: float | None
    dispersion: float | None
    linear: bool = False
    trouble: str = ""

    def values(self):
        return [None if v is None else f32(v) for v in (
            self.f, self.gmm, self.blaze, self.theta)] + [self.order] + [
            None if v is None else f32(v) for v in (self.wavelength, self.dispersion)]


_SHORT = "Insufficient information to resolve grating parameters"
_WRONG = "Impossible combination of grating parameters"


def resolve(grating: Grating, pixsize: float | None, echelle: bool) -> Grating:
    """What ecgrating finds of the missing parameters; when it cannot, a linear dispersion
    if the order, wavelength and dispersion are there."""
    f, g, b, t, m, w, d = grating.values()
    if m == 0:
        if w is None or d is None:
            raise GratingError("Prism wavelength parameters missing")
        return Grating(f, g, b, t, m, w, d, linear=True)
    if pixsize is not None:
        size = f32(pixsize)
        f = None if f is None else f32(f / size)
        d = None if d is None else f32(d * size)
    try:
        return Grating(*_ecgrating(echelle, f, g, b, t, m, w, d))
    except GratingError as error:
        f, g, b, t, m, w, d = error.args[1]
        if m is None or w is None or d is None:
            raise GratingError(error.args[0]) from None
        return Grating(f, g, b, t, m, w, d, linear=True, trouble=error.args[0])


def gratings(grating: Grating, echelle: bool) -> tuple:
    """astutil's gratings, ast_grating: the seven, in mm and degrees; what cannot be found
    raises GratingError with the seven as they were left."""
    try:
        return _ecgrating(echelle, *grating.values())
    except GratingError as error:
        reason = error.args[0]
        if reason == _SHORT:
            reason = "Insufficient information to determine grating parameters"
        raise GratingError(reason, error.args[1]) from None


def _ecgrating(e, f, g, b, t, m, w, d):
    two = f32(2)
    f = None if f is None or f <= 0 else f
    g = None if g is None or g <= 0 else f32(g / f32(1e7))
    if b is not None:
        b = f32(b / RADIAN)
        if b == 0 and t is not None and t == 0:
            t = None
    if t is not None:
        t = f32(t / RADIAN)
        if t > PI and b is not None:
            t = f32(f32(t - f32(two * PI)) + b)
    m = None if m is None or m <= 0 else m
    w = None if w is None or w <= 0 else w
    d = None if d is None or d <= 0 else d

    def sin(x):
        return math.sin(float(x))

    def cos(x):
        return math.cos(float(x))

    def out(angle):            # f32(2 b - t), the angle the light leaves by
        return f32(f32(two * b) - angle)

    def both():
        return sin(t) + sin(out(t))

    def degrees():
        return (f, None if g is None else f32(g * f32(1e7)),
                None if b is None else f32(b * RADIAN),
                None if t is None else f32(t * RADIAN), m, w, d)

    def within(x):
        if abs(x) > 1:
            raise GratingError(_WRONG, degrees())
        return float(x)

    def times(*values):        # a product in single, left to right
        product = f32(values[0])
        for value in values[1:]:
            product = f32(product * f32(value))
        return product

    def wavelength():
        return f32(both() / float(times(g, m)))

    def dispersion():
        return f32(cos(out(t)) / float(times(f, g, m)))

    def focal():
        return f32(cos(out(t)) / float(times(g, m, d)))

    def order(top, bottom):
        return max(1, nint(top / float(bottom)))

    def blaze():
        """b from g, m, w and t."""
        nonlocal b, t
        if t > PI:
            x = within(f32(float(times(g, m, w)) / (2 * cos(t))))
            b = f32(math.asin(x))
            t = f32(f32(t - f32(two * PI)) + b)
        else:
            x = within(f32(float(times(g, m, w)) - sin(t)))
            b = f32((float(t) + math.asin(x)) / 2)

    def theta(n):
        nonlocal t
        x = within(f32(float(times(g, n, w)) / (2 * sin(b))))
        t = f32(float(b) + math.acos(x)) if e else f32(float(b) - math.acos(x))

    def blaze_by_dispersion():
        nonlocal b, t
        x = f32(f32(f * d) / w)
        if t > PI:
            b = f32(math.atan(1 / (float(f32(two * x)) - math.tan(float(t)))))
            t = f32(f32(t - f32(two * PI)) + b)
        else:
            tan = math.tan(float(t))
            x = f32((tan - float(x)) / (1 + float(f32(two * x)) * tan))
            b = f32(math.atan(float(x) + math.sqrt(float(f32(f32(1) + f32(x * x))))))

    missing = "".join(n for n, v in zip("fgbtmwd", (f, g, b, t, m, w, d), strict=True)
                      if v is None)
    if "t" in missing and "b" not in missing and b == 0:
        raise GratingError(_WRONG, degrees())      # over sin 0: no angle does it
    if len(missing) < 2:
        if missing == "f":
            f = focal()
        elif missing == "g":
            g = f32(both() / float(times(m, w)))
            g = None if g == 0 else g
        elif missing == "b":
            blaze()
        elif missing == "t":
            theta(m)
        elif missing == "m":
            m = order(both(), times(g, w))
        if g is not None:
            w = wavelength()
            d = dispersion()
    elif missing == "fg":
        x = f32(both() / float(times(m, w)))
        if x == 0:
            raise GratingError(_WRONG, degrees())
        g = x
        f = focal()
    elif missing == "fb":
        blaze()
        f = focal()
    elif missing == "ft":
        theta(m)
        f = focal()
    elif missing == "fm":
        m = nint(both() / float(times(g, w)))
        f = focal()
        w = wavelength()
        d = dispersion()
    elif missing == "fw":
        w = wavelength()
        f = focal()
    elif missing == "gb":
        blaze_by_dispersion()
        g = f32(both() / float(times(m, w)))
    elif missing == "gt":
        t = f32(float(b) + math.atan(float(f32(f32(f32(two * f) * d) / w))
                                     - 1 / math.tan(float(b))))
        g = f32(both() / float(times(m, w)))
    elif missing == "gw":
        g = f32(cos(out(t)) / float(times(f, m, d)))
        if g == 0:
            g = None
        else:
            w = wavelength()
    elif missing == "gd":
        x = f32(both() / float(times(m, w)))
        if x == 0:
            raise GratingError(_WRONG, degrees())
        g = x
        d = dispersion()
    elif missing == "bt":
        x = f32(math.acos(within(times(f, g, m, d))))
        x = within(f32(float(times(g, m, w)) - sin(x)))
        t = f32(math.asin(x))
        b = f32((math.acos(float(times(f, g, m, d))) + float(t)) / 2)
    elif missing == "bm":
        blaze_by_dispersion()
        m = order(both(), times(g, w))
        x = float(times(g, m, w)) - sin(t)
        if abs(x) > 1:
            raise GratingError(_WRONG, degrees())
        b = f32((float(t) + math.asin(x)) / 2)
        w = wavelength()
        d = dispersion()
    elif missing == "bw":
        b = f32((float(t) + math.acos(within(times(f, g, m, d)))) / 2)
        w = wavelength()
    elif missing == "bd":
        blaze()
        d = dispersion()
    elif missing == "tm":
        x = f32(f32(f * d) / w)
        x = f32(float(b) + 2 * math.atan(float(x) - 1 / (2 * math.tan(float(b)))))
        n = order(sin(x) + sin(out(x)), times(g, w))
        theta(n)
        m = n
        w = wavelength()
        d = dispersion()
    elif missing == "tw":
        t = f32(float(f32(two * b)) - math.acos(within(times(f, g, m, d))))
        w = wavelength()
    elif missing == "td":
        theta(m)
        d = dispersion()
    elif missing == "mw":
        m = order(cos(out(t)), times(f, g, d))
        w = wavelength()
        d = dispersion()
    elif missing == "md":
        m = order(both(), times(g, w))
        w = wavelength()
        d = dispersion()
    elif missing == "wd":
        w = wavelength()
        d = dispersion()
    found = degrees()
    if None in found:
        raise GratingError(_SHORT, found)
    return found


def listed(echelle: Grating, cross: Grating, pixsize: float | None) -> list[str]:
    """eclist."""
    unit = "pixels" if pixsize is None else "mm"

    def g(value):
        return "INDEF" if value is None else _g(float(f32(value)))

    def length(f):
        return g(f if pixsize is None or f is None else f32(f32(f) * f32(pixsize)))

    def per(d):
        return g(d if pixsize is None or d is None else f32(f32(d) / f32(pixsize)))

    out = ["Echelle grating parameters:",
           f"  Focal length = {length(echelle.f)} {unit}",
           f"  Grating = {g(echelle.gmm)} grooves/mm",
           f"  Blaze angle = {g(echelle.blaze)} degrees",
           f"  Incidence angle = {g(echelle.theta)} degrees",
           f"  Reference order = {echelle.order}",
           f"  Blaze wavelength of reference order = {g(echelle.wavelength)} Angstroms",
           f"  Blaze dispersion of reference order = {per(echelle.dispersion)} "
           f"Angstroms/{unit}"]
    if cross.order == 0:
        return [*out, "Crossdisperser prism parameters:",
                f"  Reference wavelength = {g(cross.wavelength)} Angstroms/pixel",
                f"  Dispersion at reference wavelength = {per(cross.dispersion)} "
                f"Angstroms/{unit}"]
    return [*out, "Crossdisperser grating parameters:",
            f"  Focal length = {length(cross.f)} {unit}",
            f"  Grating = {g(cross.gmm)} grooves/mm",
            f"  Blaze angle = {g(cross.blaze)} degrees",
            f"  Incidence angle = {g(cross.theta)} degrees",
            f"  Order = {cross.order}",
            f"  Blaze wavelength = {g(cross.wavelength)} Angstroms",
            f"  Blaze dispersion = {per(cross.dispersion)} Angstroms/{unit}"]


# A grating's constants, by their place in the array the kernels take.
_F, _A, _B, _C, _CTB, _T2TB, _TT, _TB, _CB, _FX = range(10)


def _constants(g: Grating, as_iraf_f=None) -> np.ndarray:
    k = np.zeros(10, f32)
    if g.linear:
        m = f32(g.order)
        k[_F] = INDEF
        k[_A] = f32(m * f32(g.wavelength))
        k[_B] = f32(m * f32(g.dispersion))
        k[_C] = f32(f32(PI * m) * f32(g.dispersion))
    else:
        t, b = f32(g.theta), f32(g.blaze)

        def rad(x):
            return float(f32(f32(x) / RADIAN))

        k[_F] = g.f
        k[_B] = f32(f32(1e7) / f32(g.gmm))
        k[_A] = f32(float(k[_B]) * math.sin(rad(t)))
        k[_C] = f32(float(f32(k[_B] * PI)) * math.cos(rad(t)))
        k[_CTB] = math.cos(rad(b))
        k[_T2TB] = math.tan(rad(f32(2) * b))
        k[_TT] = math.tan(rad(t - b))
        k[_TB] = math.tan(rad(f32(f32(2) * b) - t))
        k[_CB] = math.cos(rad(f32(f32(2) * b) - t))
    k[_FX] = k[_F] if as_iraf_f is None else as_iraf_f
    return k


@jit
def _x2w(x, k):
    """ecx2w: the wavelength, by the order, at a pixel from the centre."""
    f = np.float32
    if k[0] == f(1.6e38):
        return f(k[1] + f(k[2] * x))
    w = f(x / k[9])
    root = math.sqrt(np.float64(f(f(1) + f(w * w))))
    return f(np.float64(k[1]) + np.float64(f(k[2] * k[8])) / root * np.float64(f(w + k[7])))


@jit
def _xdx(x, k):
    """ecxdx: the size of a pixel in wavelength, against the central one's."""
    f = np.float32
    if k[0] == f(1.6e38):
        return f(1)
    dx = f(x / k[0])
    r = f(f(dx * dx) + f(1))
    return f(np.float64(f(f(1) - f(dx * k[7]))) / math.sqrt(np.float64(f(r * f(r * r)))))


@jit
def _w2x(w, k):
    """ecw2x: the pixel of a wavelength by its order; INDEF where the light cannot go."""
    f = np.float32
    if k[0] == f(1.6e38):
        return f(f(w - k[1]) / k[2])
    x = f(f(w - k[1]) / k[2])
    if x >= f(1) or x <= -k[4]:
        return f(1.6e38)
    x = f(np.float64(x) / math.sqrt(np.float64(f(f(1) - f(x * x)))))
    return f(f(k[0] * f(x - k[7])) / f(f(1) + f(x * k[7])))


@jit
def _w2xr(w, k):
    """ecw2xr: the same for the light reflected off the other face of the grooves."""
    f = np.float32
    if k[0] == f(1.6e38):
        return f(1.6e38)
    x = f(f(w - k[1]) / k[2])
    if x >= f(1) or x <= k[4]:
        return f(1.6e38)
    x = f(np.float64(x) / math.sqrt(np.float64(f(f(1) - f(x * x)))))
    x = f(f(x - k[7]) / f(f(1) + f(x * k[7])))
    return f(f(k[0] * f(x + k[5])) / f(f(1) - f(x * k[5])))


@jit
def _delta(x, w, k):
    """ecdelta: the phase of the blaze function."""
    f = np.float32
    if k[0] == f(1.6e38):
        return f(f(k[3] / w) * x)
    d = f(x / k[0])
    d = f(1 / math.sqrt(np.float64(f(f(1) + f(d * d)))))
    return f(f(k[3] / w) * f(f(f(d * x) / k[0]) + f(k[6] * f(f(1) - d))))


@jit
def _sinc2(p):
    """(sin p / p) ** 2."""
    r = np.float32(math.sin(np.float64(p)) / np.float64(p))
    return np.float32(r * r)


@jit
def _orders_light(w, m, k):
    """The light at the blaze of all the orders, to one in this one."""
    f = np.float32
    indef = f(1.6e38)
    flux = f(1)
    for i in range(m - 1, 0, -1):
        x = _w2x(f(f(i) * w), k)
        if x == indef:
            break
        p = _delta(x, w, k)
        flux = f(flux + _sinc2(p))
        if abs(p) > f(100):
            break
    i = m
    while True:
        i += 1
        x = _w2x(f(f(i) * w), k)
        if x == indef:
            break
        p = _delta(x, w, k)
        flux = f(flux + _sinc2(p))
        if abs(p) > f(100):
            break
    for i in range(int(f(f(k[1] + k[2]) / w)), 0, -1):
        x = _w2xr(f(f(i) * w), k)
        if x == indef:
            break
        p = _delta(x, w, k)
        flux = f(flux + _sinc2(p))
        if abs(p) > f(100):
            break
    return flux


@jit
def _order(spec, m, m0, mc, w0, yc, waves, peaks, sigmas, step, nsigma, cont, temp, k, kc,
           flux0, dx0):
    """One order: the lines, the continuum, and the light the gratings send there."""
    f = np.float32
    nl = spec.size
    c2, angstrom = f(1.4388), f(1.0e-8)
    fm = f(m)
    for i in range(waves.size):
        w = f(fm * waves[i])
        p = f(peaks[i] * step)
        dx = f(fm * sigmas[i])
        x = max(f(-0.499), f(_w2x(f(w - f(nsigma * dx)), k) + yc))
        last = min(f(f(nl) - f(0.501)), f(_w2x(f(w + f(nsigma * dx)), k) + yc))
        dx = f(f(-0.5) / f(dx * dx))
        while x <= last:
            r = f(_x2w(f(x - yc), k) - w)
            j = int(f(x + f(0.5))) if x >= f(0) else -int(f(f(0.5) - x))
            spec[j] = f(np.float64(spec[j])
                        + np.float64(p) * math.exp(np.float64(f(dx * f(r * r)))))
            x = f(x + step)
    p1 = f(0)
    if temp > f(0):
        w = f(w0 * angstrom)
        x = f(math.exp(np.float64(f(c2 / f(w * temp)))))
        p1 = f(f(w * f(f(w * w) * f(w * w))) * f(x - f(1)))
    flux = _orders_light(f(f(f(m0) * w0) / fm), m, k)
    for i in range(nl):
        at = f(f(i) - yc)
        w = f(_x2w(at, k) / fm)
        p = cont
        if temp > f(0):
            x2 = f(w * angstrom)
            x1 = f(math.exp(np.float64(f(c2 / f(x2 * temp)))))
            p = f(p * f(f(p1 / f(x2 * f(f(x2 * x2) * f(x2 * x2)))) / f(x1 - f(1))))
        if p > f(0):
            spec[i] = max(f(0), f(p * f(f(1) + spec[i])))
        x = f(f(1) / flux)
        p = _delta(at, w, k)
        if p != f(0):
            x = f(x * _sinc2(p))
        s = f(0)
        if mc != 0:
            s = _w2x(f(f(mc) * w), kc)
            p = _delta(s, w, kc)
            if p != f(0):
                x = f(x * _sinc2(p))
        dx = f(f(_xdx(at, k) * f(m0)) / fm)
        if mc != 0:
            dx = f(dx * _xdx(s, kc))
        spec[i] = f(f(f(f(spec[i] * flux0) * x) * dx) / dx0)


class Echelle:
    """The spectra of an echelle and where they fall, for one image."""

    def __init__(self, echelle: Grating, cross: Grating, nc, nl, norders, xc=None, yc=None,
                 extracted=False, as_iraf=False):
        """`as_iraf`: the crossdisperser's distortion with the echelle's focal length, as
        IRAF's ecx2w takes it; it is only in the scattered light."""
        self.echelle, self.cross, self.nc, self.nl = echelle, cross, nc, nl
        self.xc = f32(f32(nc - 1) / f32(2)) if xc is None else f32(xc)
        self.yc = f32(f32(nl - 1) / f32(2)) if yc is None else f32(yc)
        self.k = _constants(echelle)
        self.mc = cross.order
        self.w0 = f32(echelle.wavelength)
        m0 = echelle.order
        self.first = max(1, m0 - (norders - 1) // 2)
        self.last = self.first + norders - 1
        self.norders = norders
        self.mw1, self.mw2 = _x2w(f32(-self.yc), self.k), _x2w(self.yc, self.k)
        if self.mc == 0:
            self.kc = np.zeros(10, f32)
            self.prism = f32(f32(cross.dispersion) / f32(cross.wavelength))
            self.xc1, self.dx0 = f32(0), f32(1)
        else:
            self.kc = _constants(cross, self.k[_F] if as_iraf else None)
            self.xc1 = f32(self.xc - _w2x(f32(f32(self.mc) * self.w0), self.kc))
            self.dx0 = _xdx(f32(self.xc - self.xc1), self.kc)
        if not extracted:       # only the orders that cross the image
            while self.first < m0 and self.column(f32(self.mw1 / f32(self.first))) >= nc:
                self.first += 1
            while self.last > m0 and self.column(f32(self.mw2 / f32(self.last))) <= 0:
                self.last -= 1

    def column(self, w) -> np.float32:
        """Where a wavelength falls across the dispersion, from 0."""
        if self.mc == 0:
            return f32(f32(f32(w - self.w0) / f32(w * self.prism)) + self.xc)
        return f32(_w2x(f32(f32(self.mc) * w), self.kc) + self.xc1)

    def random_lines(self, n, z, peak, sigma, state):
        """Lines at random over the orders: wavelength, peak and width, as observed."""
        z, peak, sigma = f32(z), f32(peak), f32(sigma)
        mwc = f32(f32(self.echelle.order) * self.w0)
        dmw = f32(self.mw2 - self.mw1)
        norders = self.last - self.first + 1
        j = max(1, self.echelle.order - (norders - 1) // 2)
        out = []
        for _ in range(n):
            w = f32(z * f32(self.mw1 + f32(dmw * urand(state))))
            w = f32(w - f32(dmw * f32(nint(f32(f32(w - mwc) / dmw)))))
            m = int(f32(f32(j) + f32(f32(norders) * urand(state))))
            out.append((f32(w / f32(m)), f32(f32(peak * urand(state)) / z),
                        f32(sigma * z)))
        return out

    def spectra(self, lines, continuum, temperature, nxsub=10, dynrange=100000.0):
        """[order, pixel], from the lowest order."""
        step = f32(f32(1) / f32(nxsub))
        nsigma = f32(math.sqrt(2.0 * math.log(float(f32(dynrange)))))
        columns = [np.array([row[i] for row in lines], f32) for i in range(3)]
        m0 = self.echelle.order
        flux = _orders_light(self.w0, m0, self.k)
        if self.mc != 0:
            p = _delta(_w2x(f32(f32(self.mc) * self.w0), self.kc), self.w0, self.kc)
            if p != 0:
                p = _sinc2(p)
                if p != 0:
                    flux = f32(flux / p)
        out = np.zeros((self.last - self.first + 1, self.nl), f32)
        for row, m in zip(out, range(self.first, self.last + 1), strict=True):
            _order(row, m, m0, self.mc, self.w0, self.yc, *columns, step, nsigma,
                   f32(continuum), f32(temperature), self.k, self.kc, flux, self.dx0)
        return out

    def scattered(self, peak) -> np.ndarray:
        """The light everywhere, by the blaze functions of the two gratings."""
        m0 = self.echelle.order
        across = np.full(self.nc, f32(peak), f32)
        if self.mc != 0:
            for i in range(self.nc):
                s = f32(f32(i) - self.xc1)
                p = _delta(s, f32(_x2w(s, self.kc) / f32(self.mc)), self.kc)
                if p != 0:
                    across[i] = f32(f32(peak) * _sinc2(p))
        along = np.ones(self.nl, f32)
        for i in range(self.nl):
            s = f32(f32(i) - self.yc)
            p = _delta(s, f32(_x2w(s, self.k) / f32(m0)), self.k)
            if p != 0:
                along[i] = _sinc2(p)
        return (along[:, None] * across[None, :]).astype(f32)

    def paint(self, data, spectra, kind: str, width: float, scattered: float = 0.0):
        """The orders added into `data`, [line, column]."""
        shape = profile(kind)
        dx = f32(shape.fwhm / f32(width))
        reach = f32(shape.centre / dx)
        if scattered > 0:
            data += self.scattered(scattered)
        for i in range(self.nl):
            w = _x2w(f32(f32(i) - self.yc), self.k)
            for row, m in zip(spectra, range(self.first, self.last + 1), strict=True):
                x = self.column(f32(w / f32(m)))
                p1 = max(f32(-0.49), f32(x - reach))
                p2 = min(f32(f32(self.nc) - f32(0.51)), f32(x + reach))
                if p1 < p2:
                    _across(data[i], shape.coeff, shape.centre, f32(row[i] / shape.flux), x,
                            dx, p1, p2, True)
