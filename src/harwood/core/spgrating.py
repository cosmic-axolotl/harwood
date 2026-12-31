"""sptime's dispersers: from what is known of a grating or a grism, the rest of it; where each
wavelength falls, at which dispersion, and with what efficiency (Schroeder & Hilliard 1980).

From iraf-community 2.18, noao/obsutil/src/sptime/grating.x, in its single precision. See
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math

import numpy as np

f32 = np.float32
PI = f32(math.pi)
HALFPI = f32(math.pi / 2)
TWOPI = f32(2 * math.pi)
RADIAN = f32(180 / math.pi)
TWO = f32(2)
ONE = f32(1)


def _double(function):
    """Fortran's functions of a real, worked out in double."""
    def of(x):
        with np.errstate(invalid="ignore"):
            return function(np.float64(x))
    return of


sin, cos, tan = _double(np.sin), _double(np.cos), _double(np.tan)
asin, acos, atan = _double(np.arcsin), _double(np.arccos), _double(np.arctan)
sqrt = _double(np.sqrt)


class GratingError(ValueError):
    """Parameters that leave no grating, or do not say which."""


def nint(x) -> int:
    return int(math.floor(abs(float(x)) + 0.5)) * (1 if x >= 0 else -1)


def _real(value):
    return None if value is None else f32(value)


class Grating:
    """gr_open. Lengths along the spectrum in mm, wavelengths in Angstroms, angles in degrees
    here and in radians inside. wb and db are the blaze's wavelength and dispersion in the
    reference order; None is what is not known."""

    def __init__(self, w, order, peak, wb, db, oref, f, gmm, blaze, n, phi, alpha=None,
                 beta=None, full=True) -> None:
        self.w, self.order, self.oref = _real(w), order, oref
        self.p = ONE if peak is None else f32(peak)
        self.f, self.g, self.blaze, self.n = map(_real, (f, gmm, blaze, n))
        self.phi, self.alpha, self.beta = map(_real, (phi, alpha, beta))
        self.wb, self.db = _real(wb), _real(db)
        self._peaks: dict[int, np.float32 | None] = {}
        self._kind()
        self._units()
        self._angles()
        if self.n is None:
            if self.type == 1:
                self.n = ONE
            elif None not in (self.wb, self.g, self.blaze):
                self.n = f32(self.g * self.wb / sin(self.blaze) + 1)
        unknown = "".join(k for k, v in (("F", self.f), ("G", self.g), ("T", self.blaze),
                                         ("A", self.alpha), ("W", self.wb), ("D", self.db),
                                         ("N", self.n)) if v is None)
        self._solve(unknown)
        if self.wb is None or self.db is None:
            raise GratingError("Insufficient information to to resolve grating parameters")
        self.full = full and None not in (self.f, self.g, self.beta, self.phi, self.n)
        if self.full:
            self._centre()
        else:
            if self.f is None:
                self.f = ONE
            self.w, self.order = self.wb, self.oref

    # ---------------------------------------------------------- what is known

    def _kind(self) -> None:
        """1 reflects and -1 transmits."""
        if self.n is not None:
            kind = 1 if self.n == 1 else -1
        elif (self.beta is not None and abs(self.beta) > 180
              or self.db is not None and self.db < 0
              or self.alpha is not None and self.alpha == self.beta or self.phi == 0):
            kind = -1
        else:
            kind = 1
        self.type = f32(kind)

    def _units(self) -> None:
        if self.wb is not None:
            self.wb = None if self.wb <= 0 else f32(self.wb * f32(self.oref))
        if self.db is not None:
            self.db = f32(self.type * f32(self.oref) * abs(self.db))
        if self.f is not None and self.f <= 0:
            self.f = None
        if self.g is not None:
            self.g = None if self.g <= 0 else f32(self.g / f32(1e7))
        for name in ("phi", "alpha", "beta", "blaze"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, f32(value / RADIAN))
        if self.beta is not None:
            if self.beta > HALFPI:
                self.beta = f32(self.beta - PI)
            elif self.beta < -HALFPI:
                self.beta = f32(self.beta + PI)

    def _angles(self) -> None:
        unknown = "".join(k for k, v in (("T", self.blaze), ("A", self.alpha),
                                         ("B", self.beta), ("P", self.phi)) if v is None)
        if unknown in ("T", "P", "TP"):
            self.phi = f32(self.alpha - self.beta)
            self.blaze = f32((self.alpha + self.beta) / TWO)
        elif unknown in ("A", "TA"):
            self.alpha = f32(self.beta + self.phi)
            self.blaze = f32((self.alpha + self.beta) / TWO)
        elif unknown == "AB":
            self.alpha = f32(self.blaze + self.phi / TWO)
            self.beta = f32(self.blaze - self.phi / TWO)
        elif unknown == "AP":
            self.alpha = f32(TWO * self.blaze - self.beta)
            self.phi = f32(self.alpha - self.beta)
        elif unknown in ("B", "TB"):
            self.beta = f32(self.alpha - self.phi)
            self.blaze = f32((self.alpha + self.beta) / TWO)
        elif unknown == "BP":
            self._mirror()
        elif unknown == "ABP":
            self.alpha = self.beta = self.blaze
            self.phi = f32(0)

    # ---------------------------------------------------------- what follows from it

    def _mirror(self) -> None:
        self.beta = f32(TWO * self.blaze - self.alpha)
        self.phi = f32(self.alpha - self.beta)

    def _sines(self):
        return self.n * sin(self.alpha) + self.type * sin(self.beta)

    def _set_wb(self) -> None:
        self.wb = f32(self._sines() / self.g)

    def _set_db(self) -> None:
        self.db = f32(self.type * cos(self.beta) / (self.f * self.g))

    def _set_f(self) -> None:
        self.f = f32(self.type * cos(self.beta) / (self.g * self.db))

    def _set_g(self, needed: bool = False) -> None:
        x = f32(self._sines() / self.wb)
        if needed:
            self._check(x != 0)
        self.g = x if x != 0 or needed else None

    @staticmethod
    def _check(good) -> None:
        if not good:
            raise GratingError("Impossible combination of grating parameters")

    def _blaze_of_alpha(self, sign) -> None:
        if self.alpha > PI:
            x = f32(sign * self.g * self.wb / (2 * cos(self.alpha)))
            self._check(abs(x) <= 1)
            self.blaze = f32(asin(x))
            self.alpha = f32(self.alpha - TWOPI + self.blaze)
        else:
            x = f32(sign * self.g * self.wb - self.n * sin(self.alpha))
            self._check(abs(x) <= 1)
            self.blaze = f32((self.alpha + asin(x)) / 2)
        self._mirror()

    def _alpha_of_blaze(self, sign) -> None:
        x = f32(sign * self.g * self.wb / (2 * sin(self.blaze)))
        self._check(abs(x) <= 1)
        self.alpha = f32(self.blaze + acos(x))
        self._mirror()

    def _tilted(self) -> None:
        """alpha, beta and the blaze from phi and where the blaze is."""
        x = f32(self.g * self.wb / (2 * cos(self.phi / TWO)))
        self.alpha = f32(self.phi / TWO + asin(x))
        self.beta = f32(self.alpha - self.phi)
        self.blaze = f32((self.alpha + self.beta) / TWO)
        self._set_db()

    def _cosine(self) -> np.float32:
        """cos(beta) from the dispersion; a little over 1 is 1."""
        x = f32(self.type * self.f * self.g * self.db)
        if abs(x) > 1:
            self._check(abs(x) <= f32(1.1))
            x = ONE
            self.db = f32(x / (self.f * self.g))
        return x

    def _solve(self, unknown: str) -> None:
        if len(unknown) <= 1:
            if unknown == "F":
                self._set_f()
            elif unknown == "G":
                self._set_g()
            elif unknown == "T":
                self._blaze_of_alpha(ONE)
            elif unknown == "A":
                self._alpha_of_blaze(self.type)
            elif unknown == "N":
                self.n = f32(self.g * self.wb / sin(self.blaze) + 1)
            if self.g is not None:
                self._set_wb()
                self._set_db()
        elif unknown == "FG":
            self._set_g(needed=True)
            self._set_f()
        elif unknown == "FT":
            self._blaze_of_alpha(self.type)
            self._set_f()
        elif unknown == "FA":
            self._alpha_of_blaze(self.type)
            self._set_f()
        elif unknown == "FW":
            self._set_wb()
            self._set_f()
        elif unknown == "GT":
            x = f32(self.type * self.f * self.db / self.wb)
            if self.alpha > PI:
                self.blaze = f32(atan(1 / (TWO * x - tan(self.alpha))))
                self.alpha = f32(self.alpha - TWOPI + self.blaze)
            else:
                x = f32((tan(self.alpha) - x) / (1 + TWO * x * tan(self.alpha)))
                self.blaze = f32(atan(x + sqrt(ONE + x * x)))
            self._mirror()
            self._set_g(needed=True)
        elif unknown == "GA":
            self.alpha = f32(self.blaze + atan(TWO * self.type * self.f * self.db / self.wb
                                               - 1 / tan(self.blaze)))
            self._mirror()
            self._set_g(needed=True)
        elif unknown == "GW":
            self.g = f32(self.type * cos(self.beta) / (self.f * self.db))
            if self.g == 0:
                self.g = None
            else:
                self._set_wb()
        elif unknown == "GD":
            self._set_g(needed=True)
            self._set_db()
        elif unknown == "TAD":
            if self.phi is None:
                self.phi = f32(0)
            self._tilted()
        elif unknown == "TAW":
            if self.phi is not None:
                self.beta = f32(acos(self._cosine()))
                self.alpha = f32(self.beta + self.phi)
                self.blaze = f32((self.alpha + self.beta) / TWO)
                self._set_wb()
        elif unknown == "TA":
            if self.phi is not None:
                self._tilted()
            else:
                self.beta = f32(acos(self._cosine()))
                x = f32(self.g * self.wb - self.type * sin(self.beta))
                self._check(abs(x) <= 1)
                self.alpha = f32(asin(x))
                self.blaze = f32((acos(self.type * self.f * self.g * self.db)
                                  + self.alpha) / 2)
                self._mirror()
        elif unknown == "TW":
            self.blaze = f32((self.alpha + acos(self.type * self.f * self.g * self.db)) / 2)
            self._mirror()
            self._set_wb()
        elif unknown == "TD":
            self._blaze_of_alpha(ONE)
            self._set_db()
        elif unknown == "AW":
            x = f32(self.type * self.f * self.g * self.db)
            self._check(abs(x) <= 1)
            self.alpha = f32(TWO * self.blaze - acos(x))
            self._mirror()
            self.wb = f32((self.n * sin(self.alpha) + sin(self.beta)) / self.g)
        elif unknown == "AD":
            self._alpha_of_blaze(ONE)
            self._set_db()
        elif unknown == "WD":
            self._set_wb()
            self._set_db()
        elif unknown == "GTA":
            x = f32(self.type * self.wb / ((self.n + self.type) * self.f * self.db))
            self.beta = f32(atan(x))
            self.alpha = self.blaze = self.beta
            self.phi = f32(0)
            self._set_g(needed=True)

    def _centre(self) -> None:
        """The grating turned so that the wavelength asked for is in the middle."""
        if self.w is None:
            self.w = f32(self.wb / f32(self.oref if self.order is None else self.order))
        if self.order is None:
            self.order = max(1, nint(self.wb / self.w))
        if self.phi != 0:
            x = f32(self.g * f32(self.order) * self.w / (2 * cos(self.phi / TWO)))
            self._check(abs(x) <= 1)
            self.alpha = f32(asin(x) + self.phi / TWO)
            self.beta = f32(asin(x) - self.phi / TWO)
        else:
            x = f32((self.g * f32(self.order) * self.w - self.type * sin(self.beta)) / self.n)
            self._check(abs(x) <= 1)
            self.alpha = f32(asin(x))
        x = f32(TWO * self.blaze - self.alpha)
        self.ca, self.sa = f32(cos(self.alpha)), f32(sin(self.alpha))
        self.cb, self.tb = f32(self.type * cos(x)), f32(tan(x))
        self.se = f32(sin(self.alpha - self.blaze))
        self.ce = f32(cos(self.alpha - self.blaze))
        self.pis = f32(PI / self.g * (self.ca if self.alpha > x else f32(cos(self.blaze))))

    # ---------------------------------------------------------- what is asked of it

    @property
    def dispersion(self) -> np.float32:
        """A/mm in the middle."""
        if not self.full:
            return f32(self.db / f32(self.order))
        return f32(self.cb / (self.g * f32(self.order) * self.f))

    @property
    def tilt(self) -> np.float32:
        return f32((self.alpha + self.type * self.beta) / TWO * RADIAN)

    @property
    def magnification(self) -> np.float32:
        return f32(self.ca / self.cb)

    def _sinbeta(self, w, m):
        if not self.full:
            return None
        sb = f32((self.g * f32(m) * w - self.n * self.sa) / self.type)
        return None if abs(sb) >= 1 else sb

    def mag(self, w, m):
        sb = self._sinbeta(w, m)
        return None if sb is None else f32(self.ca / sqrt(ONE - sb * sb))

    def _phase(self, w, tanpsi) -> np.float32:
        cospsi = f32(1 / sqrt(ONE + tanpsi * tanpsi))
        sinpsi = f32(tanpsi * cospsi)
        d = f32(self.pis / w * (self.ce * sinpsi + self.se * (ONE - cospsi)))
        if abs(d) < f32(0.01):
            d = f32(-0.01 if d < 0 else 0.01)
        return d

    def _delta(self, w, m):
        sb = self._sinbeta(w, m)
        if sb is None:
            return None
        x = f32(sb / sqrt(ONE - sb * sb))
        return self._phase(w, f32((x - self.tb) / (ONE + x * self.tb)))

    def _delta_reflected(self, w, m):
        sb = self._sinbeta(w, m)
        if sb is None:
            return None
        x = f32(PI - asin(sb))
        x = f32(TWO * self.blaze - x - self.beta)
        return self._phase(w, f32(tan(x)))

    def _peak(self, m: int):
        """The blaze's peak in an order, less the light that goes into the others."""
        w = f32(self.wb / f32(m))
        p = self._delta(w, m)
        if p is None:
            return None
        val = f32((sin(p) / p) ** 2)
        lost = f32(0)

        def orders(start, step, delta):
            nonlocal lost
            i = start
            while i >= 1:
                p = delta(w, i)
                if p is None:
                    return
                lost = f32(lost + (sin(p) / p) ** 2)
                if abs(p) > 1000:
                    return
                i += step

        orders(m - 1, -1, self._delta)
        orders(m + 1, 1, self._delta)
        if self.type > 0:
            orders(int((self.n * self.sa + self.type) / self.g / w) + 1, 1,
                   self._delta_reflected)
        val = f32(val / (val + lost))
        if self.alpha < self.beta and self.type > 0:
            val = f32(val * abs(self.ca / self.cb))
        return val

    def efficiency(self, w, m: int) -> np.float32:
        if not self.full:
            return self.p
        d = self._delta(w, m)
        if d is None:
            return f32(0)
        eff = f32((sin(d) / d) ** 2)
        if eff > 0:
            if m not in self._peaks:
                self._peaks[m] = self._peak(m)
            peak = self._peaks[m]
            eff = f32(0) if peak is None else f32(eff * self.p * peak)
        return eff

    def dispersion_at(self, w, m: int):
        """A/mm on a flat detector, or None where the order does not reach."""
        if not self.full:
            return f32(self.db / f32(m))
        sb = self._sinbeta(w, m)
        if sb is None:
            return None
        d = f32(sqrt(ONE - sb * sb) / (self.g * f32(m) * self.f))
        x = self.position(w, m) / self.f
        return f32(d / (ONE + x * x))

    def wavelength(self, x, m: int) -> np.float32:
        """At so many mm from the middle."""
        x = f32(x)
        if not self.full:
            return f32(self.wb + self.db / f32(m) * x)
        w = f32(atan(x / self.f) + self.beta)
        return f32((self.n * self.sa + self.type * sin(w)) / (self.g * f32(m)))

    def position(self, w, m: int) -> np.float32:
        if not self.full:
            return f32((w - self.wb) * f32(m) / self.db)
        x = f32((w * f32(m) * self.g - self.n * self.sa) / self.type)
        x = f32(asin(x) - self.beta)
        return f32(x * self.f)
