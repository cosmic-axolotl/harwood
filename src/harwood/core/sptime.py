"""sptime: photons from a source through an atmosphere, a telescope and a spectrograph to a
detector, and what signal to noise they leave there.

From iraf-community 2.18, noao/obsutil/src/sptime/{t_sptime,stdisperser}.x, in its single
precision. See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from . import advice, units
from .iraffmt import dtoc, printf
from .spgrating import Grating, GratingError, nint
from .sptables import BIG, TableError, Tables

f32 = np.float32
PI = f32(math.pi)
H, C = f32(6.626e-27), f32(2.99792456e18)
ZERO, ONE, TWO = f32(0), f32(1), f32(2)

SPECTRA = ("blackbody", "flambda_power", "fnu_power")
FUNITS = ("AB", "F_lambda", "F_nu", "U", "B", "V", "R", "I", "J", "H", "Ks", "K", "L", "L'",
          "M")
#: Where each broad band is, in Angstroms.
BANDS = dict(zip(FUNITS[3:], (3650, 4400, 5500, 7000, 9000, 12150, 16540, 21570, 21790, 35470,
                              37610, 47690), strict=True))
SKYSUB = ("none", "longslit", "multiap", "shuffle")
APERTURES = ("circular", "rectangular")
DISPERSERS = ("grating", "grism", "generic")
OUTPUTS = ("counts", "snr", "object", "rate", "atmosphere", "telescope", "adc", "aperture",
           "fiber", "filter", "filter2", "collimator", "disperser", "xdisperser", "corrector",
           "camera", "detector", "spectrograph", "emissivity", "thruput", "sensfunc",
           "correction")
#: Each table, and those whose parameters may name it, in the order they are looked for.
TABLES = (("spectrograph", ""), ("spectrum", "spectrograph"), ("sky", "spectrograph"),
          ("extinction", "spectrograph"), ("telescope", "spectrograph"),
          ("emissivity", "spectrograph"), ("adc", "spectrograph"), ("filter", "spectrograph"),
          ("filter2", "spectrograph"), ("aperture", "spectrograph"), ("fiber", "spectrograph"),
          ("aperture", "fiber"), ("collimator", "spectrograph"), ("disperser", "spectrograph"),
          ("xdisperser", "spectrograph"), ("corrector", "spectrograph"),
          ("camera", "spectrograph"), ("vignetting", "spectrograph"),
          ("vignetting", "camera"), ("detector", "spectrograph"), ("sensfunc", "spectrograph"))
#: The passage of the light, in the order the results list it: what st_snr1 calls it, its
#: table, and what it is worth when there is none (None: it is not there).
_PATH = (("telescope", ONE), ("adc", None), ("aperture", ONE), ("fiber", None),
         ("spectrograph", None), ("filter", None), ("filter2", None), ("disperser", None),
         ("xdisperser", None), ("corrector", None), ("collimator", ONE), ("camera", ONE),
         ("vignetting", None), ("detector", ONE))
LISTED = (("telescope", "Telescope"), ("adc", "ADC"), ("aperture", "Aperture"),
           ("fiber", "Fiber"), ("filter", "Filter"), ("filter2", "Filter"),
           ("spectrograph", "Spectrograph"), ("collimator", "Collimator"),
           ("disperser", "Disperser"), ("xdisperser", "Cross disperser"),
           ("corrector", "Corrector"), ("camera", "Camera"), ("vignetting", "Vignetting"),
           ("detector", "Detector DQE"))
MAXITER = 50


_SPEC = re.compile(r"%(\d*)(?:\.(\d+))?([dfgshtw%])")


def say(text: str, *values) -> str:
    """IRAF's sprintf, with %40t to go to a column and %10w for blanks."""
    values = list(values)
    out, at = "", 0
    for m in _SPEC.finditer(text):
        out += text[at:m.start()]
        at = m.end()
        width, places, kind = int(m[1] or 0), None if m[2] is None else int(m[2]), m[3]
        if kind == "%":
            out += "%"
        elif kind == "t":
            out += " " * (width - 1 - len(out.rsplit("\n", 1)[-1]))
        elif kind == "w":
            out += " " * width
        else:
            value = values.pop(0)
            if kind == "d":
                value = str(int(value))
            elif kind == "h":
                value = dtoc(float(value), places, "h")
            elif kind != "s":
                value = printf(float(value), kind, places, width or None)
            out += value.rjust(width)
    return out + text[at:]


def match(word: str, names) -> int | None:
    """strdic: the name it is, or the only one it begins."""
    if word in names:
        return names.index(word)
    found = [k for k, name in enumerate(names) if word and name.startswith(word)]
    return found[0] if len(found) == 1 else None


def ccm(wave, rv) -> np.float32:
    """A(lambda) / A(V) of Cardelli, Clayton & Mathis (1989)."""
    x = float(max(f32(0.3), min(f32(10), f32(10000) / f32(wave))))
    if x < 1.1:
        a, b = 0.574 * x ** 1.61, -0.527 * x ** 1.61
    elif x < 3.3:
        y = x - 1.82
        a = np.polyval([0.32999, -0.77530, 0.01979, 0.72085, -0.02427, -0.50447, 0.17699, 1],
                       y)
        b = np.polyval([-2.09002, 5.30260, -0.62251, -5.38434, 1.07233, 2.28305, 1.41338, 0],
                       y)
    elif x < 8:
        y = (x - 4.67) ** 2
        a = 1.752 - 0.316 * x - 0.104 / (y + 0.341)
        b = -3.090 + 1.825 * x + 1.206 / (y + 0.263)
        if x >= 5.9:
            y = x - 5.9
            a += -0.04473 * y ** 2 - 0.009779 * y ** 3
            b += 0.2130 * y ** 2 + 0.1207 * y ** 3
    else:
        y = x - 8
        a = -1.072 - 0.628 * y + 0.137 * y ** 2 - 0.070 * y ** 3
        b = 13.670 + 4.257 * y - 0.420 * y ** 2 + 0.374 * y ** 3
    return f32(a + b / float(rv))


@dataclass
class Result:
    """st_snr1's: photons of the source and of the background, and what comes of them."""

    nobj: np.float32 = ZERO
    nbkg: np.float32 = ZERO
    snr: np.float32 = ZERO
    thruput: np.float32 = ZERO
    ext: np.float32 | None = None
    parts: dict = field(default_factory=dict)
    nmag: np.float32 = ZERO
    bkg: np.float32 = ZERO
    ndark: np.float32 = ZERO
    noise: np.float32 = ZERO
    full_noise: float = 0.0


@dataclass
class Graph:
    """One of the outputs: its title, its labels and its curves."""

    name: str
    title: list[str]
    xlabel: str
    ylabel: str
    x: np.ndarray
    curves: list[tuple[str, int, np.ndarray]]       # label, 1 to 4, values
    limits: tuple[float, float] | None = None


class Setup:
    """t_sptime's structure: everything about the observation, from the parameters given and,
    for those left empty, from the tables."""

    def __init__(self, given: dict, search: list[str]) -> None:
        self.given = given
        self.tab = tab = Tables(search)
        self.spectrum = None
        self.notes: list = []
        for name, other in TABLES:
            self._load(name, other)
        tab.load("abjohnson", "abjohnson")
        self.units = self.text("units", "spectrograph", "Angstroms")
        self.un, self.ang = units.decode(self.units), units.decode("angstroms")
        self._source()
        self.seeing = self.real("seeing", "spectrograph", 1.0)
        self.airmass = self.real("airmass", "spectrograph", 1.0)
        self.phase = self.real("phase", "spectrograph", 0.0)
        self.thermal = self.real("thermal", "telescope", 0.0)
        for name, value in (("seeing", self.seeing), ("scale", self._scale())):
            if value <= 0:
                advice.fail(f"{name} must be greater than 0", f"give --{name}")
        self.wave = self._angstroms(self.real("wave", "spectrograph"))
        self.orders = [self.integer("order", "spectrograph"),
                       self.integer("xorder", "spectrograph")]
        self._aperture()
        self.angles = [self.real("inoutangle", "spectrograph"),
                       self.real("xinoutangle", "spectrograph")]
        self.bins = [self.integer("xbin", "detector", 1), self.integer("ybin", "detector", 1)]
        self.gain = self.real("gain", "detector", 1.0)
        self.rdnoise = self.real("rdnoise", "detector", 0.0)
        self.dark = self.real("dark", "detector", 0.0)
        self.blocked = self.text("block", "filter", "no") == "yes"
        self._sky()
        self.minexp = self.real("minexp", "spectrograph", 0.01)
        self.maxexp = self.real("maxexp", "spectrograph", 3600.0)
        if self.minexp <= 0:
            self.minexp = f32(0.01)
        self.maxexp = max(self.maxexp, self.minexp)
        self.subpixels = max(1, self.integer("subpixels", "spectrograph", 1))
        self.colfl = self.real("colfl", "collimator") or self._or("collimator", "fl", 1.0)
        self.camfl = self.real("camfl", "camera") or self._or("camera", "fl", 1.0)
        self.disptype: list[str | None] = [None, None]
        self.gr: list[Grating | None] = [None, None]
        self._disperser("disperser", 0)
        self._disperser("xdisperser", 1)
        self._sizes()
        self._reference()
        self.saturation = self.real("saturation", "detector", BIG)
        self.dnmax = self.real("dnmax", "detector", BIG)
        self.nexp, self.time = 1, ZERO

    # -------------------------------------------------- parameters

    def real(self, param: str, table: str, default=None):
        value = self.given.get(param)
        if value is None:
            try:
                value = self.tab.real(table, "spectrograph", param)
            except TableError:
                value = default
        return None if value is None else f32(value)

    def integer(self, param: str, table: str, default=None):
        value = self.given.get(param)
        if value is None:
            value = self.real(param, table)
            value = default if value is None else nint(value)
        return value

    def text(self, param: str, table: str, default: str = "") -> str:
        value = str(self.given.get(param) or "")
        if not value.strip():
            try:
                value = self.tab.text(table, "spectrograph", param)
            except TableError:
                value = ""
        return value or default

    def _or(self, table: str, param: str, default: float):
        try:
            return self.tab.real(table, "", param)
        except TableError:
            return f32(default)

    def _load(self, name: str, other: str) -> None:
        text = "".join(str(self.given.get(name) or "").split())
        if not text and other:
            text = "".join(self.text(name, other).split())
        if text == "none":
            return
        if name == "spectrum":
            text = text or "blackbody"
            known = match(text, SPECTRA)
            if known is not None and text == SPECTRA[known]:
                self.spectrum = text
                return
        if text:
            self.tab.load(name, text)

    def _angstroms(self, value):
        if value is None:
            return None
        return units.convert([value], self.un, self.ang, real=True)[0]

    def shown(self, wave) -> np.float32:
        """Angstroms in the units asked for."""
        return units.convert([wave], self.ang, self.un, real=True)[0]

    def shown_width(self, width, wave) -> np.float32:
        """A width in Angstroms, at a wavelength, in the units asked for."""
        if self.un.kind == units.WAVE and not self.un.inverse and not self.un.log:
            return self.shown(width)
        ends = units.convert([float(wave) - float(width) / 2, float(wave) + float(width) / 2],
                             self.ang, self.un)
        return f32(abs(ends[1] - ends[0]))

    # -------------------------------------------------- the observation

    def _source(self) -> None:
        self.refwave = self._angstroms(self.real("refwave", "spectrum"))
        self.refflux = self.real("refflux", "spectrograph", 10.0)
        name = self.text("funits", "spectrograph", "AB")
        k = match(name, FUNITS)
        if k is None:
            advice.fail(f"unknown flux units '{name}'", "use " + ", ".join(FUNITS))
        self.funits = FUNITS[k]
        self.param = ZERO
        if self.spectrum == "blackbody":
            self.param = self.real("temperature", "spectrograph", 6000.0)
        elif self.spectrum is not None:
            self.param = self.real("index", "spectrograph", 0.0)
        self.rv = self.real("R", "spectrum", 3.1)
        self.av = f32(self.rv * self.real("E", "spectrum", 0.0))

    def _scale(self):
        return self.real("scale", "telescope", 10.0)

    def _aperture(self) -> None:
        tab = self.tab
        if "aperture" not in tab:
            round_ = "fiber" in tab or self.real("diameter", "spectrograph") is not None
            tab.load("aperture", "circle" if round_ else "slit")
        kind = self.text("aptype", "aperture")
        if not kind:
            try:
                kind = tab.text("aperture", "", "type")
            except TableError:
                # The help: two columns are of a circle.
                kind = "rectangular" if tab.all["aperture"].ndim == 2 else "circular"
        k = match(kind, APERTURES)
        if k is None:
            advice.fail(f"Unknown aperture type ({kind})", "use circular or rectangular")
        self.aptype = APERTURES[k]
        if self.aptype == "circular":
            size = None
            if "fiber" in tab:
                size = self.real("diameter", "fiber")
                if size is not None and size > 0:
                    size = f32(size * self._scale())
            if size is None:
                size = self.real("diameter", "aperture", -2.0)
            self.apsize = [size, size]
        else:
            self.apsize = [self.real("width", "aperture", -2.0),
                           self.real("length", "aperture", -100.0)]

    def _sky(self) -> None:
        self.nskyaps = 0
        default = "none"
        if "sky" in self.tab or ("emissivity" in self.tab and self.thermal > 0):
            default = "multiap" if self.aptype == "circular" else "longslit"
        name = self.text("skysub", "spectrograph", default)
        k = match(name, SKYSUB)
        if k is None:
            advice.fail(f"unknown sky subtraction '{name}'", "use " + ", ".join(SKYSUB))
        self.skysub = SKYSUB[k]
        if self.skysub == "multiap":
            self.nskyaps = self.integer("nskyaps", "spectrograph", 10)

    def _disperser(self, name: str, k: int) -> None:
        tab, x = self.tab, "x" if k else ""
        kind = self.text(f"{x}disptype", name)
        if not kind:
            try:
                kind = tab.text(name, "spectrograph", "type")
            except TableError:
                kind = "" if k else "generic"
        if not kind:
            return
        which = match(kind, DISPERSERS)
        if which is None:
            advice.fail(f"unknown disperser type '{kind}'",
                             "use " + ", ".join(DISPERSERS))
        kind = self.disptype[k] = DISPERSERS[which]
        f = f32(self.camfl * f32(1000))

        def get(param, *old):
            value = self.real(x + param, name)
            for other in old:
                if value is None:
                    value = self._of(name, other)
            return value

        try:
            if kind == "generic":
                gr = Grating(self.wave, self.orders[k], get("eff", "reflectance"),
                             get("wavelength", "wavelength"), get("dispersion", "dispersion"),
                             1, f, None, None, 1, self.angles[k], full=False)
            else:
                g = get("gmm", "gmm")
                if kind == "grating":
                    oref = self.integer(x + "oref", name)
                    if oref is None:
                        oref = nint(self._of(name, "oref") or ONE)
                    known = (get("eff", "reflectance"), get("wavelength", "wavelength"),
                             get("dispersion", "dispersion"), oref, f)
                    blaze, last = get("blaze", "blaze"), (ONE, self.angles[k])
                else:
                    blaze = get("blaze", "prism")
                    known = (get("eff", "transmission"), None, None, 1, f)
                    last = (self._refraction(name, x, self.orders[k]), ZERO)
                try:
                    both = (blaze, blaze) if kind == "grism" else (None, None)
                    gr = Grating(self.wave, self.orders[k], *known, g, blaze, *last, *both)
                except GratingError as error:
                    g, blaze = f32(300), f32(6)
                    both = (blaze, blaze) if kind == "grism" else (None, None)
                    gr = Grating(self.wave, self.orders[k], *known, g, blaze, *last, *both)
                    self.notes.append(advice.warn(
                        f"{name}: {error}, so it is taken to have 300 lines/mm and a blaze "
                        "of 6 degrees", f"give --{x}gmm and --{x}blaze, or what says them: "
                        f"--{x}wavelength and --{x}dispersion"))
        except GratingError as error:
            advice.fail(f"{name}: {error}",
                             f"give --{x}wavelength and --{x}dispersion for a generic one, "
                             f"--{x}gmm and --{x}blaze for a grating, and --{x}indexref too "
                             "for a grism; and see that --wave is within its reach")
        self.gr[k] = gr
        if self.wave is None:
            self.wave = gr.w
        if self.orders[k] is None:
            self.orders[k] = gr.order
        for order in range(self.orders[k] - 1, self.orders[k] + 2):
            try:
                table = tab.text(name, "spectrograph", f"eff{order}")
            except TableError:
                continue
            tab.load(f"{x}eff{order}", table)

    def _of(self, name: str, param: str):
        try:
            return self.tab.real(name, "spectrograph", param)
        except TableError:
            return None

    def _refraction(self, name: str, x: str, order):
        n = self.real(x + "indexref", name)
        if order is not None and (order != 1 or n is None):
            n = self._of(name, f"index{order}") or n
        if n is None:
            n = self._of(name, "index1")
        if n is None:
            advice.fail(f"{name}: a grism needs its index of refraction",
                             f"give --{x}indexref, or index1 in its table")
        return n

    def _sizes(self) -> None:
        """Arcseconds, millimetres and pixels at the detector."""
        self.area = f32(f32(10000) * self.real("area", "telescope", 1.0))
        self.telscale = self._scale()
        self.pixsize = self.real("pixsize", "detector", 0.02)
        ratio = f32(self.colfl / self.camfl)
        self.scale = []
        for k, param in enumerate(("apmagdisp", "apmagxdisp")):
            scale = self.telscale
            mag = self.gr[k].mag(self.wave, self.orders[k]) if self.gr[k] else None
            if mag is not None:
                scale = f32(scale / mag)
            scale = f32(scale * ratio)
            scale = f32(scale * self.real(param, "spectrograph", 1.0))
            self.scale.append(f32(scale * self.pixsize * f32(self.bins[k])))
        self.apsize = [f32(-s * self.scale[k]) if s < 0 else s
                       for k, s in enumerate(self.apsize)]
        res = self.real("resolution", "camera")
        self.res = TWO if res is None else f32(res / self.pixsize)
        disp = f32(abs(self.gr[0].dispersion) * self.pixsize * f32(self.bins[0]))
        x = f32(ONE + min(self.seeing, self.apsize[0]) / self.scale[0])
        self.disp = [disp, f32(disp * max(TWO, self.res, x))]
        x = f32(self.apsize[1] / self.scale[1] + self.res)
        npix = max(1, int(f32(x + f32(0.999))))
        self.nobjpix, self.limited = npix, True
        if self.aptype == "rectangular":
            x = f32(min(self.apsize[1], f32(3) * self.seeing) / self.scale[1] + self.res)
            wanted = int(f32(x + f32(0.999)))
            self.nobjpix = min(npix, wanted)
            self.limited = wanted >= npix
        self.nskypix = {"none": 0, "longslit": max(0, npix - self.nobjpix),
                        "multiap": npix * self.nskyaps, "shuffle": npix}[self.skysub]

    def _reference(self) -> None:
        """The reference flux in ergs/s/cm^2/A."""
        self.reffl = ZERO
        if self.spectrum is None:
            return
        if self.refwave is None:
            self.refwave = self.wave
        if self.funits in BANDS:
            self.refwave = f32(BANDS[self.funits])
        mag = float(self.refflux)
        if self.funits in ("F_lambda", "F_nu"):
            if self.refflux < 0:
                advice.fail(f"Monochromatic flux ({self.funits.replace('_', '-')}) must "
                                 "be greater than 0", "give --refflux in ergs/s/cm^2")
            self.reffl = self.refflux
            if self.funits == "F_nu":
                self.reffl = f32(self.refflux * C / (self.refwave * self.refwave))
            return
        if self.funits in BANDS:
            mag = float(f32(self.refflux + self.tab.at("abjohnson", self.refwave)))
        self.reffl = f32(10.0 ** (-0.4 * (mag + 5 * math.log10(self.refwave) + 2.40)))

    # -------------------------------------------------- the photons

    def flux(self, w) -> np.float32:
        if self.spectrum is None:
            flux = self.tab.at("spectrum", w)
        elif self.spectrum == "blackbody":
            k = f32(1.4338e8)
            flux = f32((math.exp(min(f32(30), k / (self.refwave * self.param))) - 1)
                       / (math.exp(min(f32(30), k / (w * self.param))) - 1))
            flux = f32(self.reffl * f32(self.refwave / w) ** 5 * flux)
        else:
            power = float(self.param)
            if self.spectrum == "fnu_power":
                power = -2.0 - power
            flux = f32(self.reffl * float(w / self.refwave) ** power)
        if self.av != 0:
            at = self.refwave if self.refwave is not None else BIG
            flux = f32(flux * 10.0 ** (0.4 * float(self.av)
                                       * float(ccm(at, self.rv) - ccm(w, self.rv))))
        return flux

    def dispeff(self, k: int, w, order) -> np.float32 | None:
        gr = self.gr[k]
        if gr is None:
            return None
        name = ("disperser", "xdisperser")[k]
        table = f"{'x' if k else ''}eff{order}"
        if table not in self.tab and order == 1 and name in self.tab \
                and self.tab.all[name].ndim != 0:
            table = name
        if table not in self.tab:
            return gr.efficiency(w, order)
        eff = self.tab.at(table, w)
        low, high = self.tab.all[table].range()
        at = min(f32(high), max(f32(low), w))
        if at != w:
            there = gr.efficiency(at, order)
            eff = f32(eff / there * gr.efficiency(w, order)) if there != 0 else ZERO
        return eff

    def _part(self, name: str, w, orders):
        if name == "disperser":
            return self.dispeff(0, w, orders[0])
        if name == "xdisperser":
            return self.dispeff(1, w, orders[1])
        if name == "aperture":
            wide = f32(self.apsize[0] / self.seeing)
            if self.aptype == "circular":
                return self.tab.at(name, wide)
            return self.tab.at2(name, wide, f32(self.apsize[1] / self.seeing))
        if name == "vignetting":
            return self.tab.at(name, self.gr[0].position(w, orders[0]))
        return self.tab.at(name, w)

    def _background(self, w) -> np.float32:
        try:
            sky = self.tab.at2("sky", w, self.phase)
        except TableError:
            try:
                sky = self.tab.at("sky", w)
            except TableError:
                sky = ZERO
        sky = f32(sky / (C * H / w))
        thermal = ZERO
        if self.thermal > 0 and "emissivity" in self.tab:
            try:
                thermal = self.tab.at("emissivity", w)
                k = min(f32(30), f32(1.43877e8) / (w * self.thermal))
                # 2 c (arcsec/rad)^2 (A/cm) (A/cm)^-4
                thermal = f32(float(thermal) * 1.41e24 / float(w) ** 4 / (math.exp(k) - 1))
            except TableError:
                thermal = ZERO
        bkg = f32(sky + thermal)
        if self.aptype == "circular":
            return f32(bkg * PI * (self.apsize[0] / TWO) ** 2)
        # The pixels go along the slit: IRAF takes their size along the dispersion.
        return f32(bkg * self.apsize[0] * self.scale[self.along_slit] * f32(self.nobjpix))

    #: Of `scale`, the one the background's area goes by.
    along_slit = 1

    def snr1(self, w, flux, time, orders, nobj=ZERO, nbkg=ZERO) -> Result:
        """An order's photons, on top of those the others left."""
        if w < 0 or flux < 0:
            return Result()
        out = Result(nobj, nbkg)
        tobs = f32(time / TWO) if self.skysub == "shuffle" else f32(time)
        disp = self.gr[0].dispersion_at(w, orders[0])
        if disp is None:
            return out
        disp = f32(disp * self.pixsize * f32(self.bins[0]) / f32(self.subpixels))
        w1 = f32(w - disp * f32(self.subpixels + 1) / TWO)
        for i in range(1, self.subpixels + 1):
            w = f32(w1 + disp * f32(i))
            out.ext = None
            if "extinction" in self.tab and self.tab.all["extinction"].ndim:
                out.ext = f32(10 ** (-0.4 * float(self.tab.at("extinction", w))
                                     * float(self.airmass)))
            out.parts = {}
            through = ONE
            for name, default in _PATH:
                try:
                    part = self._part(name, w, orders)
                except TableError:
                    part = default
                if part is not None:
                    part = max(ZERO, part)
                    through = f32(through * part)
                    out.parts[name] = part
            out.thruput = through
            out.nmag = f32(flux / (C * H / w))
            n = f32(out.nmag * self.area * through * tobs * disp)
            if out.ext is not None:
                n = f32(n * out.ext)
            out.nobj = f32(out.nobj + _whole(n))
            out.bkg = self._background(w)
            ap = out.parts["aperture"]
            n = f32(out.bkg * self.area * through / ap * tobs * disp) if ap > 0 else ZERO
            out.nbkg = f32(out.nbkg + _whole(n))
        npix, read = f32(self.nobjpix), f32(self.rdnoise * self.rdnoise)
        out.ndark = _whole(f32(npix * self.dark * f32(time)))
        noise = f32(out.nobj + out.nbkg + out.ndark + npix * read)
        full = float(noise)
        if self.skysub == "none":
            out.nobj = f32(out.nobj + out.nbkg)
            out.nbkg = ZERO
        elif self.nskypix > 0:
            one = f32(((out.nbkg + out.ndark) / npix + read) / f32(self.nskypix))
            noise = f32(noise + one)
            full += float(one) * self.nobjpix ** 2
        out.noise = f32(math.sqrt(noise))
        out.full_noise = math.sqrt(full)
        out.snr = f32(out.nobj / out.noise) if out.noise > 0 else out.nobj
        return out

    def snr(self, wave, time) -> tuple[Result, list, list]:
        """st_snr: at a wavelength, with the orders that fall on it. The photons of the source
        and of the background are the total, and those of the order before, of the one
        looked at and of the next."""
        wave = f32(wave)
        nobj, nsky = [ZERO] * 4, [ZERO] * 4
        overlap = (self.disptype[1] is None and not self.blocked
                   and self.disptype[0] in ("grating", "grism"))
        order = self.orders[0]
        result = self.snr1(wave, self.flux(wave), time, self.orders)
        if not overlap:
            nobj[0] = nobj[2] = result.nobj
            nsky[0] = nsky[2] = result.nbkg
            return result, nobj, nsky
        for j in (1, 2, 3):
            i = order + j - 2
            if i < 1:
                continue
            if i == order:
                nobj[j], nsky[j] = result.nobj, result.nbkg
                continue
            w = f32(wave * f32(order) / f32(i))
            other = self.snr1(w, self.flux(w), time, [i, self.orders[1]])
            nobj[j], nsky[j] = other.nobj, other.nbkg
            nobj[0] = f32(nobj[0] + nobj[j])
            nsky[0] = f32(nsky[0] + nsky[j])
        if nobj[0] or nsky[0]:
            result = self.snr1(wave, self.flux(wave), time, self.orders, nobj[0], nsky[0])
        nobj[0], nsky[0] = result.nobj, result.nbkg
        return result, nobj, nsky

    # -------------------------------------------------- how long

    def expose(self) -> None:
        """The exposures the time given is divided in, or those the S/N asked for takes."""
        time = self.real("time", "spectrograph")
        goal = self.real("sn", "spectrograph", 25.0)
        if time is not None:
            if time <= 0:
                advice.fail("Total Exposure Time must be greater than 0", "give --time")
            self.nexp = max(1, int(f32(time / self.maxexp + f32(0.99))))
            self.time = f32(time / f32(self.nexp))
            return
        if goal <= 0:
            advice.fail("Desired S/N must be greater than 0", "give --sn, or --time")
        nexp, low, high = 1, self.minexp, self.maxexp
        time, snr = high, ZERO
        square = f32(goal * goal)

        def needed(x):
            return f32(x * square / (f32(nexp) * snr * snr))

        for _ in range(MAXITER):
            if snr > 0:
                x, before = time, nexp
                time = needed(time)
                if time > high:
                    nexp *= max(1, int(f32(time / high + f32(0.99))))
                    time = needed(x)
                if time < low and nexp > 1:
                    nexp = max(1, int(f32(f32(nexp) * time / low)))
                    time = needed(x)
                time = max(low, min(high, time))
                if abs(time - x) <= 1e-6 * abs(x) and nexp == before:
                    break
            result, nobj, nsky = self.snr(self.wave, time)
            snr = result.snr
            counts = f32(nobj[0] + nsky[0])
            over = None
            if time > low and snr < goal:
                if counts > self.saturation:
                    over = self.saturation
                elif counts / self.gain > self.dnmax:
                    over = f32(self.gain * self.dnmax)
            if over is not None:
                time, snr = f32(time * f32(nexp)), f32(snr * snr * f32(nexp))
                nexp = int(f32(f32(nexp) * (ONE + counts / over)))
                time, snr = f32(time / f32(nexp)), f32(math.sqrt(snr / f32(nexp)))
                high = max(low, time)
                continue
            if abs((goal - math.sqrt(nexp) * snr) / goal) < 0.001:
                break
        else:
            self.notes.append(advice.warn(
                f"the S/N of {goal:g} was not reached in {MAXITER} tries",
                "look at the S/N the results give; a longer --maxexp, or --time, may do"))
        self.nexp, self.time = nexp, time

    def pixels(self) -> int:
        return self.integer("ndisp", "detector", 2048)

    def waves(self) -> np.ndarray:
        """Points across the detector, in Angstroms."""
        npix = self.pixels()
        nw = max(1, min(self.integer("nw", "spectrograph", 101), npix))
        if nw == 1:
            return np.array([self.wave], f32)
        x1 = f32(f32(npix) * self.pixsize)
        dx = f32(x1 / f32(nw - 1))
        x1 = f32(-x1 / TWO)
        return np.array([self.gr[0].wavelength(f32(x1 + dx * f32(i)), self.orders[0])
                         for i in range(nw)], f32)


def _whole(n) -> np.float32:
    n = max(ZERO, n)
    return f32(int(n)) if n < 100000 else n
