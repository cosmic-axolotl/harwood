"""starfocus and psfmeasure: the size of many stars, by star, by focus and by image.

From iraf-community 2.18, noao/obsutil/src/starfocus/{t_starfocus,stfprofile}.x. The
measuring itself is core/starfocus.py's. See LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import starfocus as stf
from .iraffmt import printf

f32 = np.float32
SIZES = ("Radius", "FWHM", "GFWHM", "MFWHM")


@dataclass(eq=False)
class Star:
    """A measurement: a star, in an image, at a focus (IRAF's sfd)."""

    image: str
    id: int
    x: float
    y: float
    focus: float | None = None
    radius: float = 0.0
    np: int = 0
    npmax: int = 0
    background: float = 0.0
    background1: float = 0.0
    nsat: int = 0
    flux: float = 0.0
    ellip: float = 0.0
    pa: float = 0.0
    enclosed: object = None
    derivative: object = None
    low: float = 0.0
    high: float = 0.0
    last: float = 1.0
    r: float = 0.0
    dfwhm: float = 0.0
    gfwhm: float = 0.0
    mfwhm: float = 0.0
    moved: float = 0.0                 #: from the first centre to the last, in pixels
    beta: float = 0.0
    sigma: float = 0.0
    alpha: float = 0.0
    fwhms: np.ndarray | None = None
    width: float = 0.0
    deleted: bool = False


@dataclass(eq=False)
class Group:
    """The measurements of a star, at a focus or in an image: `n` not left out, `nf` its
    focuses, `ni` its images; the focus, width and flux are the star's best or the mean."""

    key: object
    members: list[Star]
    n: int = 0
    nf: int = 0
    ni: int = 0
    focus: float | None = None
    width: float | None = None
    flux: float | None = None

    def kept(self) -> list[Star]:
        return [s for s in self.members if not s.deleted]


@dataclass(eq=False)
class Measures:
    """The task's settings, the measurements and what comes of them (IRAF's sf)."""

    task: str = "starfocus"
    size: str = "FWHM"
    level: float = 0.5
    beta: float | None = None
    scale: float = 1.0
    radius: float = 5.0
    buffer: float = 5.0
    swidth: float = 5.0
    saturation: float | None = None
    iterations: int = 2
    ncols: int = 0
    nlines: int = 0
    xcenter: float | None = None
    ycenter: float | None = None
    overplot: bool = False
    all: list[Star] = field(default_factory=list)
    stars: list[Group] = field(default_factory=list)
    focuses: list[Group] = field(default_factory=list)
    images: list[Group] = field(default_factory=list)
    best: Star | None = None
    focus: float | None = None
    width: float | None = None
    flux: float | None = None

    # ------------------------------------------------------------ one star

    def measure(self, data, star: Star, integer: bool, saturated=None) -> None:
        """stf_find to stf_fwhms, `iterations` times; `saturated` is called when there are
        saturated pixels, the first time."""
        for turn in range(self.iterations):
            star.radius = max(3.0, self.radius if turn == 0 else 3.0 * star.dfwhm)
            star.npmax = star.np = int(stf.r2i(f32(star.radius))) + 1
            raster, x1, y1, star.x, star.y = stf._find(data, star.x, star.y, star.radius,
                                                       self.buffer, self.swidth)
            if turn == 0:
                first = star.x, star.y
            star.moved = float(np.hypot(star.x - first[0], star.y - first[1]))
            if integer:
                raster = stf._dither(raster)
            star.background, miso = stf._background(raster, x1, y1, star.x, star.y,
                                                    star.radius, self.buffer, self.swidth)
            star.background1 = star.background
            star.nsat = 0
            if self.saturation is not None:
                j, i = np.mgrid[y1:y1 + raster.shape[0], x1:x1 + raster.shape[1]]
                near = (int(star.x) - i) ** 2 + (int(star.y) - j) ** 2 <= star.radius ** 2
                star.nsat = int((raster[near] >= self.saturation).sum())
                if star.nsat and turn == 0 and saturated is not None:
                    saturated()
            profile, flux, star.ellip, star.pa = stf._measured(
                raster, x1, y1, star.x, star.y, star.background, miso, star.radius,
                star.npmax)
            star.flux = float(f32(flux))
            self._differentiate(star, profile)
            self.widths(star)
            self.levels(star)

    def _differentiate(self, star: Star, profile, averaged: bool = True) -> None:
        """The enclosed flux's interpolant, and its derivative's, over np of its points."""
        star.enclosed = stf._spline(profile)
        slope = stf._derivative(star.enclosed, star.np, averaged) / self.scale ** 2
        star.low, star.high = float(slope.min()), float(slope.max())
        star.derivative = stf._spline(slope)
        at = np.arange(1, star.np + 1)
        over = np.flatnonzero(stf.r2i(stf.i2r(at) + 0.25) > star.np)
        star.last = float(over[0]) if over.size else float(star.np)

    def widths(self, star: Star) -> None:
        """stf_widths."""
        star.r = stf._radius(star.enclosed, star.np, self.level) * self.scale
        star.dfwhm = stf._dfwhm(star.derivative, star.np) * self.scale
        star.gfwhm, star.mfwhm, star.beta, star.sigma, star.alpha = stf._models(
            star.enclosed, star.np, self.beta, self.scale)
        self.choose(star)

    def choose(self, star: Star) -> None:
        star.width = {"Radius": star.r, "FWHM": star.dfwhm, "GFWHM": star.gfwhm,
                      "MFWHM": star.mfwhm}[self.size]

    def levels(self, star: Star) -> None:
        """stf_fwhms: the FWHM by the radius of each 5% of the flux."""
        level = np.arange(1, 20) * 0.05
        r = np.array([stf._radius(star.enclosed, star.np, v) for v in level]) * self.scale
        if self.size == "GFWHM":
            star.fwhms = 2 * r * np.sqrt(math.log(2) / np.log(1 / (1 - level)))
        else:
            r = r / np.sqrt((1 - level) ** (1 / (1 - star.beta)) - 1)
            star.fwhms = 2 * r * math.sqrt(2 ** (1 / star.beta) - 1)

    def normalize(self, star: Star, x: float | None = None, y: float | None = None) -> None:
        """stf_norm: the enclosed flux 1 at radius x; or y there, by another background; or,
        with neither, at its highest again."""
        at = np.arange(1, star.npmax + 1)
        profile = star.enclosed(at).astype(float)
        if x is None or x <= 0:
            change = star.background - star.background1
            star.background = star.background1
            profile = profile + change * stf.i2r(at) ** 2
            profile = profile / profile[:star.np].max()
        else:
            there = float(star.enclosed(max(1.0, min(float(star.np), float(stf.r2i(x))))))
            if y is None:
                if there <= 0:
                    return
                profile = profile / there
            else:
                change = (y - there) / x ** 2
                star.background -= change
                profile = profile + change * stf.i2r(at) ** 2
        self._differentiate(star, profile, averaged=False)

    def rescale(self, scale: float) -> None:
        """:scale. Every size goes with it, not only the one shown as in IRAF."""
        by, self.scale = scale / self.scale, scale
        for star in self.all:
            for name in ("r", "dfwhm", "gfwhm", "mfwhm", "sigma", "alpha"):
                setattr(star, name, getattr(star, name) * by)
            star.fwhms = star.fwhms * by
            star.derivative = stf._spline(star.derivative(np.arange(1, star.np + 1)) / by ** 2)
            star.low, star.high = star.low / by ** 2, star.high / by ** 2
            self.choose(star)

    def model(self, star: Star, r: np.ndarray):
        """stf_model: the fitted model's profile and enclosed flux at each radius."""
        dr = 0.25 * self.scale
        r = np.asarray(r, float)
        if self.size == "GFWHM":
            def flux(at):
                return 1 - np.exp(-np.minimum(at ** 2 / (2 * star.sigma ** 2), 50))
        else:
            def flux(at):
                return 1 - (1 + (at / star.alpha) ** 2) ** (1 - star.beta)
        middle = flux(np.array([dr, 2 * dr])) / np.array([dr ** 2, 4 * dr ** 2])
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = (flux(r + dr) - flux(np.abs(r - dr))) / (4 * r * dr)
        return (np.where(r <= dr, (middle[1] - middle[0]) / dr * r + middle[0], slope),
                flux(r))

    # ------------------------------------------------------------ all of them

    def organize(self, stars: list[Star]) -> None:
        """stf_organize: by star, by focus (the brightest first) and by image."""
        def by(key):
            groups: dict = {}
            for star in stars:
                groups.setdefault(key(star), []).append(star)
            return [Group(k, members) for k, members in groups.items()]

        self.all = stars
        self.stars, self.focuses = by(lambda s: s.id), by(lambda s: s.focus)
        self.images = by(lambda s: s.image)
        self.fit()
        flux = {star: g.flux or 0 for g in self.stars for star in g.members}
        for group in self.focuses:
            group.members.sort(key=lambda s: -flux[s])
        for group in self.stars:
            group.members.sort(key=lambda s: math.inf if s.focus is None else s.focus)

    def star_of(self, star: Star) -> Group:
        return next(g for g in self.stars if star in g.members)

    def focus_of(self, star: Star) -> Group:
        return next(g for g in self.focuses if star in g.members)

    def image_of(self, star: Star) -> Group:
        return next(g for g in self.images if star in g.members)

    def magnitude(self, flux: float) -> float:
        return -2.5 * math.log10(flux / self.flux) + 0.0

    @property
    def nstars(self) -> int:
        return sum(g.n > 0 for g in self.stars)

    @property
    def nfocus(self) -> int:
        return sum(g.n > 0 for g in self.focuses)

    def kept(self) -> list[Star]:
        return [s for s in self.all if not s.deleted]

    def fit(self) -> None:
        """stf_fitfocus: each star's best focus, and the means, by the stars' flux."""
        for group in [*self.stars, *self.focuses, *self.images]:
            kept = group.kept()
            group.n = len(kept)
            group.nf = len({s.focus for s in kept})
            group.ni = len({s.image for s in kept})
        kept = self.kept()
        self.best = min(kept, key=lambda s: s.width) if kept else None
        total = total_f = focus = width = f32(0)
        self.flux = 0.0
        for group in self.stars:
            members = group.kept()
            if not members:
                group.focus = group.width = group.flux = None
                continue
            m = f32(0)
            for s in members:
                m = f32(m + f32(s.flux))
            m = f32(m / f32(len(members)))
            group.flux = float(m)
            narrow: dict[float, float] = {}
            for s in members:
                if s.focus is not None:
                    narrow[s.focus] = min(s.width, narrow.get(s.focus, math.inf))
            if narrow:
                x = sorted(narrow)
                y = [narrow[v] for v in x]
                j = y.index(min(y))
                group.focus, group.width = x[j], y[j]
                if 0 < j < len(x) - 1:
                    group.focus, group.width = parabola(x[j - 1:j + 2], y[j - 1:j + 2])
                total_f = f32(total_f + m)
                focus = f32(focus + f32(m * f32(group.focus)))
            else:
                group.focus, group.width = None, max(s.width for s in members)
            total = f32(total + m)
            width = f32(width + f32(m * f32(group.width)))
            self.flux = max(self.flux, group.flux)
        self.width = float(f32(width / total)) if total > 0 else None
        self.focus = float(f32(focus / total_f)) if total_f > 0 else None
        flux = {star: g.flux for g in self.stars for star in g.members}
        for group in self.focuses:
            weight = mean = f32(0)
            for s in group.kept():
                m = f32(flux[s])
                weight, mean = f32(weight + m), f32(mean + f32(m * f32(s.width)))
            group.width = float(f32(mean / weight)) if group.n else None

    # ------------------------------------------------------------ what is said

    def title(self) -> str:
        """stf_title of all."""
        percent = f"{int(f32(100) * f32(self.level))}%"
        if self.focus is None:
            if self.size == "Radius":
                start = f"  {'Average ' if len(self.kept()) > 1 else ''}{percent} enclosed " \
                        "flux radius of "
            else:
                start = ("  Average full" if len(self.kept()) > 1 else "  Full") + \
                    f" width at half maximum ({self.size}) of "
            return start + f"{self.width:.4f}"
        many = self.nfocus > 1
        start = ("Average best focus" if many else "Average focus") if self.nstars > 1 else (
            "Best focus" if many else "Focus")
        size = f"{percent} enclosed flux radius" if self.size == "Radius" else self.size
        return f"  {start} of {_g(self.focus, 6)} with {size} of {self.width:.2f}"

    def star_title(self, s: Star) -> str:
        beta = f" ({s.beta:3.1f})" if self.size == "MFWHM" else ""
        text = (f"{s.image} @ ({s.x:.2f}, {s.y:.2f}): {self.size}={s.width:.2f}{beta}, "
                f"e={s.ellip:.2f}, pa={int(s.pa)}")
        flux = self.star_of(s).flux
        if flux is not None and flux != self.flux:
            text += f" , m={self.magnitude(flux):.2f}"
        return text if s.focus is None else text + f", f={_g(s.focus, 4)}"

    def group_title(self, group: Group) -> str:
        """Of a star's measurements."""
        first = group.members[0]
        name = ("Best focus estimate" if group.nf > 1 else "Average star" if group.n > 1
                else group.kept()[0].image)
        text = (f"{name} @ ({first.x:.2f}, {first.y:.2f}): {self.size}={group.width:.2f}, "
                f"m={self.magnitude(group.flux):.2f}")
        return text if group.focus is None else text + f", f={_g(group.focus, 4)}"

    def focus_title(self, group: Group) -> str:
        """Of the measurements at a focus."""
        f = "" if group.key is None else _g(group.key, 4)
        if group.ni == 1:
            text = group.kept()[0].image + (f" at focus {f}" if f else "") + " with average"
        else:
            text = f"Focus {f} with average" if f else "Average"
        return f"{text} {self.size} of {group.width:.2f}"

    def log(self) -> list[str]:
        """stf_log, but for its first line."""
        moffat = self.size == "MFWHM"
        out = ["", f"{'Image':>15s} {'Column':>7s} {'Line':>7s} {'Mag':>7s}"
                   + (f" {'Focus':>7s}" if self.focus is not None else "")
                   + f" {self.size:>7s}" + (f" {'Beta':>4s}" if moffat else "")
                   + f" {'Ellip':>7s} {'PA':>7s} {'SAT':>3s}"]
        for group in self.images:
            for k, s in enumerate(group.kept()):
                line = (f"{s.image[:15] if k == 0 else '':>15s} {s.x:7.2f} {s.y:7.2f} "
                        f"{self.magnitude(s.flux):7.2f}")
                if s.focus is not None:
                    line += f" {_g(s.focus, 6):>7s}"
                line += f" {s.width:7.3f}" + (f" {s.beta:4.1f}" if moffat else "")
                out.append(line + f" {s.ellip:7.2f} {int(s.pa):7d}"
                           + ("  *" if s.nsat else ""))
        out.append("")
        if self.nstars > 1:
            lines = [f"  {self.group_title(g)}" for g in self.stars if g.n > 1]
            out += [*lines, ""] if lines else []
        if self.nfocus > 1:
            lines = [f"  {self.focus_title(g)}" for g in self.focuses if g.n > 1]
            out += [*lines, ""] if lines else []
        return [*out, self.title()]


def _g(value: float, digits: int) -> str:
    return printf(float(value), "g", digits)


def parabola(x, y) -> tuple[float, float]:
    """stf_parab: the bottom of the parabola through three points."""
    x13, x23 = f32(x[0]) - f32(x[2]), f32(x[1]) - f32(x[2])
    y13, y23 = f32(y[0]) - f32(y[2]), f32(y[1]) - f32(y[2])
    x13, x23, y13, y23 = (float(v) for v in (x13, x23, y13, y23))
    c = (y13 - y23 * x13 / x23) / (x13 * x13 - x23 * x23 * x13 / x23)
    b = (y23 - c * x23 * x23) / x23
    low = f32(-b / (2 * c))
    height = f32(float(f32(y[2])) + b * float(low) + c * float(low) * float(low))
    return float(f32(low + f32(x[2]))), float(height)
