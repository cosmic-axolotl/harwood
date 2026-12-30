"""ccdtime's arithmetic: exposure time, magnitude and signal to noise of a star, for a
telescope, a detector and a filter of a table of rates.

Two of the three are given and the third comes out. The star's rate and the sky's are
scaled from the filter's at 20th magnitude: by the telescope's area, the airmass, the
detector's quantum efficiency, and the sky by the phase of the Moon. The noise is the
star's, the sky's under it, the dark's and the readout's, over 1.4 (seeing / pixel)^2
pixels, nine at least. In single precision, in IRAF's order.

From iraf-community 2.18: noao/obsutil/src/ccdtime/t_ccdtime.x, ccddb.x. See
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import astfunc, iraffmt

f32 = np.float32
FOLDER = Path(__file__).resolve().parent.parent / "data" / "iraf" / "ccdtime"
TOL = f32(0.0001)


class DatabaseError(ValueError):
    """An entry or a value the table does not have: IRAF's words."""


def database(name: str) -> tuple[str, Path]:
    """The name to print and the file: kpno and ctio are IRAF's two, however written."""
    short = name.removeprefix("ccdtime$").removesuffix(".dat")
    own = Path(name)
    if not own.is_file() and (FOLDER / f"{short}.dat").is_file():
        return f"ccdtime${short}.dat", FOLDER / f"{short}.dat"
    return name, own


def _rows(path: Path) -> list[list[str]]:
    return [astfunc.words(line)[:3]
            for line in path.read_text(encoding="latin-1").splitlines()]


def names(path: Path, kind: str) -> list[str]:
    """The entries of a kind: telescope, detector or filter."""
    return [row[2] for row in _rows(path) if len(row) == 3 and row[0] == kind]


def entry(path: Path, kind: str, name: str) -> dict[str, str]:
    """dbopen: the values of an entry, whatever the case of its name."""
    wanted = "".join(name.split()).lower()
    found: dict[str, str] | None = None
    seen = False
    for row in _rows(path):
        if found is None:
            if len(row) == 3 and row[0] == kind:
                seen = True
                if row[2].lower() == wanted:
                    found = {kind: name}
            continue
        if row and row[0] in ("end", kind):
            break
        if len(row) == 3 and row[0] != "#":
            found[row[0]] = row[2]
    if found is None:
        raise DatabaseError(f"DBOPEN: Database entry not found ({name if seen else kind})")
    return found


def number(card: dict[str, str], name: str, a: str, b: str) -> np.float32:
    """dbgetd: a value, the one for these two others first: dqe(U,4m), dqe(4m,U),
    dqe(U), dqe(4m), dqe."""
    for key in (f"{name}({a},{b})", f"{name}({b},{a})", f"{name}({a})", f"{name}({b})", name):
        if key in card:
            value = iraffmt.ctod(card[key])
            if value is None:
                raise DatabaseError(f"DBGETD: Database parameter not double ({name})")
            return f32(value)
    raise DatabaseError(f"DBGSTR: Database parameter not found ({name})")


@dataclass
class Rates:
    """One filter's: the star's and the sky's electrons a second, at 20th magnitude."""

    filter: str
    star: np.float32
    sky: np.float32


@dataclass
class Setup:
    """The telescope and detector, and the rates of each filter."""

    rates: list[Rates]
    pixsize: np.float32
    npix: np.float32
    dark: np.float32
    nread: np.float32


def _power(base: float, exponent) -> float:
    return math.pow(base, float(exponent))


def setup(path: Path, telescope: str, detector: str, filters: list[str], summed: int,
          seeing: float, airmass: float, phase: float) -> Setup:
    tel, det = entry(path, "telescope", telescope), entry(path, "detector", detector)
    seeing, airmass, phase = f32(seeing), f32(airmass), f32(phase)
    p = phase if phase < 14 else f32(f32(28) - phase)
    rates: list[Rates] = []
    pixsize = npix = dark = nread = f32(0)
    for name in filters:
        try:
            card = entry(path, "filter", name)
        except DatabaseError:
            continue
        aper = number(tel, "aperture", name, detector)
        scale = number(tel, "scale", name, detector)
        trans = number(tel, "transmission", name, detector)
        dqe = number(det, name, name, telescope)
        nread = number(det, "rdnoise", name, telescope)
        dark = number(det, "dark", name, telescope)
        pixsize = f32(float(number(det, "pixsize", name, telescope))
                      * float(f32(f32(scale / f32(1000)) * f32(summed))))
        ratio = f32(seeing / pixsize)
        area = f32(f32(f32(1.4) * f32(ratio * ratio)) + f32(0.5))
        npix = f32(max(9, int(math.floor(float(area) + 0.5))))
        try:
            ext = number(card, "extinction", telescope, detector)
        except DatabaseError:
            ext = f32(1)
        starmag = number(card, "mag", telescope, detector)
        counts = number(card, "star", telescope, detector)
        sky0, sky1, sky2 = (number(card, f"sky{k}", telescope, detector) for k in range(3))
        lum = f32(_power(10.0, f32(f32(0.4) * f32(starmag - f32(20)))))
        star = f32(float(f32(f32(f32(counts * lum) * f32(aper * aper)) * trans))
                   * _power(10.0, f32(f32(f32(0.4) * f32(f32(1) - airmass)) * ext)))
        star = f32(star * dqe)
        sky = f32(f32(sky0 + f32(sky1 * p)) + f32(f32(sky2 * p) * p))
        sky = f32(float(f32(star * f32(pixsize * pixsize)))
                  * _power(10.0, f32(f32(f32(20) - sky) / f32(2.5))))
        rates.append(Rates(name, star, sky))
    return Setup(rates, pixsize, npix, dark, nread)


@dataclass
class Row:
    """A line of the table: what was asked, and what each thing gives."""

    filter: str
    time: np.float32
    magnitude: np.float32
    snr: np.float32
    star: np.float32
    sky: np.float32
    star_noise: float
    sky_noise: float
    ccd_noise: float


def _counts(s: Setup, r: Rates, light, t):
    """Electrons of star, sky and dark in t seconds, and the noise of all."""
    nstar = f32(light * t)
    nsky = f32(r.sky * t)
    ndark = f32(s.dark * t)
    inner = f32(f32(nsky + ndark) + f32(s.nread * s.nread))
    noise = f32(math.sqrt(float(f32(nstar + f32(s.npix * inner)))))
    return nstar, nsky, ndark, noise


def _row(s: Setup, r: Rates, t, m, snr, nstar, nsky, ndark) -> Row:
    ccd = f32(s.npix * f32(ndark + f32(s.nread * s.nread)))
    return Row(r.filter, t, m, snr, nstar, nsky, math.sqrt(float(nstar)),
               math.sqrt(float(f32(s.npix * nsky))), math.sqrt(float(ccd)))


def times(s: Setup, magnitude: float, snr: float) -> list[Row]:
    mag, snr = f32(magnitude), f32(snr)
    lum = f32(_power(10.0, f32(f32(0.4) * f32(f32(20) - mag))))
    out = []
    for r in s.rates:
        light = f32(r.star * lum)
        a = f32(f32(light / snr) * f32(light / snr))
        b = f32(-f32(light + f32(s.npix * f32(r.sky + s.dark))))
        c = f32(f32(-s.npix) * f32(s.nread * s.nread))
        root = math.sqrt(float(f32(f32(b * b) - f32(f32(f32(4) * a) * c))))
        t = f32((float(-b) + root) / float(f32(f32(2) * a)))
        nstar, nsky, ndark, noise = _counts(s, r, light, t)
        out.append(_row(s, r, t, mag, f32(nstar / noise), nstar, nsky, ndark))
    return out


def magnitudes(s: Setup, time: float, snr: float) -> list[Row]:
    """By substituting again: the noise depends on the star's own light."""
    t, snr = f32(time), f32(snr)
    out = []
    for r in s.rates:
        m = f32(20)
        for _ in range(100):
            light = f32(float(r.star) * _power(10.0, f32(f32(0.4) * f32(f32(20) - m))))
            nstar, nsky, ndark, noise = _counts(s, r, light, t)
            m = f32(20.0 - 2.5 * math.log10(float(f32(f32(snr * noise) / f32(t * r.star)))))
            found = f32(nstar / noise)
            if abs(f32(f32(1) - f32(found / snr))) <= TOL:
                break
        out.append(_row(s, r, t, m, found, nstar, nsky, ndark))
    return out


def ratios(s: Setup, time: float, magnitude: float) -> list[Row]:
    t, mag = f32(time), f32(magnitude)
    lum = f32(_power(10.0, f32(f32(0.4) * f32(f32(20) - mag))))
    out = []
    for r in s.rates:
        nstar, nsky, ndark, noise = _counts(s, r, f32(r.star * lum), t)
        out.append(_row(s, r, t, mag, f32(nstar / noise), nstar, nsky, ndark))
    return out


def table(shown: str, telescope: str, detector: str, summed: int, seeing: float,
          airmass: float, phase: float, s: Setup, blocks: list[list[Row]]) -> str:
    """The table as ccdtime prints it."""
    from .astfunc import formatted
    from .evvexpr import CHAR, INT, REAL, Op, scalar

    def line(fmt: str, *values) -> str:
        ops = [Op(CHAR, v) if isinstance(v, str) else
               scalar(INT if isinstance(v, int) else REAL, v) for v in values]
        return formatted(fmt, ops)[0]

    out = line("Database: %-20s  Telescope: %-10s  Detector: %-10s\n", shown, telescope,
               detector)
    out += line("  Sum: %-2d  Arcsec/pixel: %-4.2f  Pixels/star: %-4.1f\n", summed,
                s.pixsize, s.npix)
    out += line("  Seeing: %-.3g  Airmass: %-4.2f  Phase: %-4.1f\n", float(seeing),
                float(airmass), float(phase))
    out += line("\n%7s %7s %7s %7s %7s %7s %s\n", "Filter", "Time", "Mag", "SNR", "Star",
                "Sky/pix", "   Noise contributions")
    out += line("%47w %7s %7s %7s\n", "Star", "Sky", "CCD")
    for rows in blocks:
        out += "\n"
        for r in rows:
            out += line("%7s %7.2f %7.1f %7.1f %7.1f %7.1f %7.2f %7.2f %7.2f\n",
                        r.filter[:7], *(float(v) for v in (
                            r.time, r.magnitude, r.snr, r.star, r.sky, r.star_noise,
                            r.sky_noise, r.ccd_noise)))
    return out + "\n"
