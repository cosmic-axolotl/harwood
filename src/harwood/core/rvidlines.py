"""IRAF's rvidlines (noao.rv, noao/rv/rvidlines): radial velocities from lines
marked by eye in a spectrum. It is an older fork of identify, compiled with
ID_TASK = RVIDLINES: the coordinates are the spectrum's own (no dispersion fit),
f fits a redshift instead, a line list is matched at that redshift, and the log
gives each line's velocity and the heliocentric correction from the header.

What follows from the code, kept:

* the redshift is the weighted mean of (observed - rest) / rest over the lines
  with a rest coordinate and weight, its rms the weighted spread, its error the
  rms over sqrt(n - 1); Vobs is c times it, c = 2.997925e5 km/s;
* the status line gives pixel, observed, observed at rest (by the redshift),
  rest and the velocity residual -- c times the redshift residual when that is
  under 0.01, else the redshift residual itself;
* the heliocentric correction (vrot + vbary + vorb of DATE-OBS, UT, RA, DEC and
  EPOCH, keywpars' names, at the image's OBSERVAT or the observatory parameter)
  is computed for each spectrum shown, and its failure said once a run;
* moving to another line or aperture keeps the redshift in hand: the line kept
  before gets its features back but not its redshift (id_getid restores those
  only with a dispersion fit, which rvidlines never has); one never seen gets
  the database's record, or keeps the features in hand;
* at the end, with saved lines, the log goes through them in the order first
  seen, each with its features and the redshift they give, and the database is
  written from the last of them; each record's redshift is the one in hand then,
  and its aplow and aphigh the spectrum last shown -- IRAF's database says so;
* the redshift read back from a database is a real (dtgetr), seven digits;
* y gives each peak the coordinate list matched, and an unmatched one the label
  last matched (id_identify's local, never reset);
* b fits the marked lines and the background together (gemission or
  gabsorption), as m does each line alone with those types: Gaussians by
  Levenberg-Marquardt in real (iddeblend.x), the background from two marks or
  from the lowest (highest) points on either side;
* an error caught (a Gaussian not found, a record not read) is said again after
  the key and keeps the status line from being printed, unless a coordinate
  update clears it, as IRAF's errcode() does.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import cursorfile, iraffmt
from . import units as unitsmod
from .center1d import center1d
from .gtools import DRAWN, GTools

f32 = np.float32
VLIGHT = 2.997925e5
INDEFD = 1.6e308
MAX_REAL = 3.4028234663852886e38
EPSILONR = f32(1.192092896e-07)
EMISSION, ABSORPTION, GEMISSION, GABSORPTION = 1, 2, 3, 4
FTYPES = ("emission", "absorption", "gemission", "gabsorption")
LABELS = ("none", "index", "pixel", "coord", "user", "both")
PAN, ZOOM = 1, 2
CMDS = ("show", "features", "image", "nsum", "database", "read", "write", "add",
        "coordlist", "match", "maxfeatures", "minsep", "zwidth", "labels", "fwidth",
        "ftype", "cradius", "threshold")
SPECIAL = ("first", "middle", "x", "y", "z", "last", "column", "line", "band")

HELP = """?  Help                   l  Match list             w  Window graph
a  Affect all features    m  Mark feature           y  Find peaks
b  Deblend                n  Next feature           z  Zoom graph
c  Center feature(s)      o  Go to line             +  Next feature
d  Delete feature(s)      p  Pan graph              -  Previous feature
f  Fit velocity           q  Quit                   .  Nearest feature
i  Initialize             r  Redraw graph
j  Preceding line         t  Reset position
k  Next line              u  Enter coordinate"""

#: the keys, for the window's strip
KEYS = [("m", "mark"), ("f", "velocity"), ("l", "list"), ("y", "peaks"),
        ("b", "deblend"), ("c", "centre"), ("d", "delete"), ("u", "rest"),
        ("t", "move"), ("z", "zoom"), ("p", "pan"), ("j k o", "line"),
        ("w", "window"), ("q", "quit")]


class RvidlinesError(ValueError):
    """What rvidlines stops on, in IRAF's words."""


def is_indef(value) -> bool:
    return value is None or abs(value) >= 1e308


def nint(value) -> int:
    v = float(value)
    return int(np.floor(v + 0.5)) if v >= 0 else -int(np.floor(-v + 0.5))


def strdic(word: str, words) -> int:
    """strdic: 1-based, a unique abbreviation allowed; 0 for none."""
    if word in words:
        return words.index(word) + 1
    found = [i for i, w in enumerate(words, 1) if w.startswith(word)] if word else []
    return found[0] if len(found) == 1 else 0


def _skip_label(text: str) -> str | None:
    """id_label: the text without the blanks and quotes at its ends; None for none."""
    stripped = text.strip(" \t\"'")
    return stripped or None


def _fmt(value, fmt: str, decpl: int | None, width: int | None = None,
         double: bool = True) -> str:
    """printf's %w.dX of a double; INDEF as IRAF prints it."""
    if is_indef(value):
        text = "INDEF"
    else:
        text = iraffmt.printf(float(value), fmt, decpl, width=width, double=double)
    return text.rjust(width) if width else text


def _scan(text: str | None) -> tuple[float | None, str, int]:
    """scan(), gargd and gargwrd: the number, the rest of the line, and nscan."""
    from .rvsao import Scan

    if text is None:
        return None, "", -1
    s = Scan(text)
    value = s.d()
    if value is None:
        return None, "", 0
    rest = text[s.ip:]
    return value, rest, 2 if rest.strip() else 1


def _bool(text: str | None, default: bool) -> bool:
    """scan() and gargb: yes/no, true/false; anything else leaves it."""
    if text is None:
        return default
    words = text.split()
    if not words:
        return default
    word = words[0].lower()
    if word in ("yes", "y", "true", "t", "+"):
        return True
    if word in ("no", "n", "false", "f", "-"):
        return False
    return default


@dataclass
class Feature:
    pix: float
    fit: float
    user: float                     #: INDEFD when none
    wts: float = 1.0
    fwidth: float = 4.0
    ftype: int = EMISSION
    label: str | None = None


@dataclass
class Saved:
    """id_sid: what is kept of a line left."""
    line: tuple[int, int]
    ap: tuple[int, int]
    features: list
    nfeatures: int
    shift: float
    redshift: float
    rmsred: float
    zhelio: float
    current: int
    newfeatures: bool
    newcv: bool
    newdb: bool
    nalloc: int = 0


@dataclass
class Tick:
    x: float
    y: float
    upward: bool
    label: str = ""


@dataclass
class Graph:
    """What id_graph draws."""
    title: str
    subtitle: str
    xlabel: str
    window: tuple[float, float, float, float]
    x: np.ndarray
    y: np.ndarray
    ticks: list[Tick] = field(default_factory=list)
    rest: tuple[float, float] | None = None     #: the top axis, at rest
    overlays: list = field(default_factory=list)  #: (x, y, kind) of a Gaussian fit
    ylabel: str = ""
    kind: str = "line"
    mark: str = "plus"
    logs: tuple[bool, bool] = (False, False)
    #: where harwood draws other than IRAF, and why
    differs: str = ""


# ------------------------------------------------------------------ the image

class Source:
    """id_map and id_maphdr: the image, its spectra and the line in hand."""

    def __init__(self, name: str, section: str = "middle line", nsum: str = "10") -> None:
        from . import shdr, splot

        text = str(name)
        base, given = splot.section_of(text)
        image = base
        for ext in (".fits", ".fit", ".imh"):
            if image.endswith(ext):
                image = image[: -len(ext)]
                break
        self.image = image                       #: ID_IMAGE, without extension
        path = base if Path(base).exists() else f"{image}.fits"
        nsum_words = str(nsum).split()
        try:
            nsum1 = int(nsum_words[0]) if nsum_words else 1
        except ValueError as error:
            raise RvidlinesError("Error in 'nsum' parameter") from error
        try:
            nsum2 = int(nsum_words[1]) if len(nsum_words) > 1 else nsum1
        except ValueError:
            nsum2 = nsum1
        nsum1, nsum2 = max(1, nsum1), max(1, nsum2)
        from astropy.io import fits

        with fits.open(path, memmap=False) as hdul:
            shape = tuple(reversed(hdul[0].data.shape)) if hdul[0].data is not None else ()
        ndim = len(shape)
        lens = tuple(shape) + (1,) * (3 - ndim)
        sec = given
        if not sec and ndim > 1:
            sec = self._section(section, lens, ndim)
        x1, x2 = [1, 1, 1], [lens[0], lens[1], lens[2]]
        self._id_section(sec, x1, x2)
        i = 1
        if ndim > 1 and abs(x1[1] - x2[1]) >= abs(x1[i - 1] - x2[i - 1]):
            i = 2
        if ndim > 2 and abs(x1[2] - x2[2]) >= abs(x1[i - 1] - x2[i - 1]):
            i = 3
        if ndim > 3:
            raise RvidlinesError("Image dimension greater than 3 not allowed")
        j, k = {1: (2, 3), 2: (1, 3), 3: (1, 2)}[i]
        self.line = [(x1[j - 1] + x2[j - 1]) // 2, (x1[k - 1] + x2[k - 1]) // 2]
        self.maxline = [lens[j - 1], lens[k - 1]]
        self.nsum = [min(self.maxline[0], nsum1), min(self.maxline[1], nsum2)]
        self.img = splot.open_image(path, i, tuple(self.nsum))
        smw = self.img.smw
        self.smw = smw
        self.format = smw.format
        if smw.format in (shdr.MS, shdr.ES):
            self.maxline = [lens[1], lens[2]]
            self.nsum = [1, 1]
            self.line = [max(1, min(self.maxline[0], self.line[0])), 1]
            self.aps = [shdr.shdr_open(smw, self.img.data, self.image, n, 1, None).ap
                        for n in range(1, self.maxline[0] + 1)]
        else:
            self.aps = None
        self.ldim = smw.ldim
        self.laxis = smw.laxis[0]

    @staticmethod
    def _section(text: str, lens, ndim: int) -> str:
        words = text.split()[:3]
        n = len(words)
        wrd = words + [""] * (3 - n)
        X = 3
        if n == 0:
            a, b, c = X, 2, 2
        elif n == 1:
            a, b, c = strdic(wrd[0], SPECIAL), 2, 2
        elif n == 2:
            a = strdic(wrd[0], SPECIAL)
            if a >= X:
                b = strdic(wrd[1], SPECIAL)
            else:
                b = a
                a = strdic(wrd[1], SPECIAL)
                wrd[1] = wrd[0]
            c = 2
            wrd[2] = wrd[1]
        else:
            a = strdic(wrd[0], SPECIAL)
            if a >= X:
                b = strdic(wrd[1], SPECIAL)
                c = strdic(wrd[2], SPECIAL)
            else:
                b = a
                a = strdic(wrd[1], SPECIAL)
                if a >= X:
                    c = strdic(wrd[2], SPECIAL)
                    wrd[1] = wrd[0]
                else:
                    c = b
                    b = a
                    a = strdic(wrd[2], SPECIAL)
                    wrd[2] = wrd[1]
                    wrd[1] = wrd[0]
        if a in (3, 8):
            i, j, k = 1, 2, 3
        elif a in (4, 7):
            i, j, k = 2, 1, 3
        elif a in (5, 9):
            i, j, k = 3, 1, 2
        else:
            raise RvidlinesError(
                "Error in section specification or non-unique abbreviation")

        def pick(code, word, axis):
            if code == 1:
                return 1
            if code == 2:
                return (1 + lens[axis - 1]) // 2
            if code == 6:
                return lens[axis - 1]
            try:
                return int(word)
            except ValueError as error:
                raise RvidlinesError("Error in section specification") from error

        line1, line2 = pick(b, wrd[1], j), pick(c, wrd[2], k)
        if ndim == 2:
            if i == 1:
                return f"[*,{line1}]"
            if i == 2:
                return f"[{line1},*]"
            raise RvidlinesError("Error in section specification")
        if ndim == 3:
            return {1: f"[*,{line1},{line2}]", 2: f"[{line1},*,{line2}]",
                    3: f"[{line1},{line2},*]"}[i]
        raise RvidlinesError("Image dimension greater than 3 not allowed")

    @staticmethod
    def _id_section(text: str, x1: list, x2: list) -> None:
        s = text.strip()
        if not s:
            return
        if not (s.startswith("[") and s.endswith("]")):
            raise RvidlinesError("Error in image section specification")
        for n, part in enumerate(s[1:-1].split(",")[:3]):
            part = part.strip()
            step = None
            if part.count(":") == 2 or (part.startswith("*") and ":" in part):
                part, step = part.rsplit(":", 1)
            if part in ("*", ""):
                continue
            if part in ("-*", "-"):
                x1[n], x2[n] = x2[n], x1[n]
                continue
            try:
                if ":" in part:
                    a, b = part.split(":")
                    x1[n], x2[n] = int(a), int(b)
                else:
                    x1[n] = x2[n] = int(part)
            except ValueError as error:
                raise RvidlinesError("Error in image section specification") from error
            del step

    def open(self, line: tuple[int, int]):
        """shdr_open of a line: for multispec and equispec the band is always 1."""
        from . import shdr

        second = 1 if self.format in (shdr.MS, shdr.ES) else line[1]
        return shdr.shdr_open(self.smw, self.img.data, self.image, line[0], second, None)


# ---------------------------------------------------------------- the peaks

def _is_local_max(index: int, d, maxima: bool) -> bool:
    """The fork's is_local_max (its own peaks.gx, older than identify's): a plateau's
    centre, a maximum or with maxima off a minimum. Its right-hand loop tests the
    left index, so it runs past the data at the last pixel; harwood calls that no
    peak (centring there fails anyway). One pixel short of the end, the right is
    not looked at, as IRAF's test for the end is one short."""
    npts = d.size
    value = d[index - 1]
    i, nleft = index - 1, 0
    while i >= 1:
        if d[i - 1] != value:
            break
        nleft += 1
        i -= 1
    j, nright = index + 1, 0
    while True:
        if j > npts:
            return False
        if d[j - 1] != value:
            break
        nright += 1
        j += 1
    if maxima:
        def beyond(a, b):
            return a > b
    else:
        def beyond(a, b):
            return a < b
    if i == 0 and j == npts:
        return False
    if i == 0:
        return not beyond(d[j - 1], value)
    if j == npts:
        return not beyond(d[i - 1], value)
    if beyond(d[i - 1], value) or beyond(d[j - 1], value):
        return False
    return (nleft - nright) in (0, 1)


def find_peaks(data, contrast: float, separation: int, edge: int, nmax: int,
               threshold: float) -> list[float]:
    """The fork's find_peaks: maxima, or minima with a negative contrast; the
    threshold a floor for maxima (and contrast times the strongest), a ceiling for
    minima; the strongest first, the weaker of two within separation dropped, the
    nmax strongest kept, in position order."""
    d = np.asarray(data, dtype=f32)
    npts = d.size
    maxima = contrast >= 0.
    x = [i for i in range(1, npts + 1) if _is_local_max(i, d, maxima)]
    if edge > 0:
        x = [v for v in x if edge < v <= npts - edge]
    y = [d[v - 1] for v in x]
    if x:
        if maxima:
            lcut = max(f32(threshold), f32(f32(contrast) * max(y)))
            keep = [k for k in range(len(x)) if not y[k] < lcut]
        else:
            lcut = f32(threshold)
            keep = [k for k in range(len(x)) if not y[k] > lcut]
        x, y = [x[k] for k in keep], [y[k] for k in keep]
    rank = sorted(range(len(x)), key=(lambda k: -y[k]) if maxima else (lambda k: y[k]))
    xs: list = list(x)
    for a in range(len(rank)):
        if xs[rank[a]] is None:
            continue
        for b in range(a + 1, len(rank)):
            if xs[rank[b]] is not None and abs(xs[rank[a]] - xs[rank[b]]) < separation:
                xs[rank[b]] = None
    if nmax < len(xs):
        n = 0
        for k in rank:
            if xs[k] is None:
                continue
            n += 1
            if n > nmax:
                xs[k] = None
    return [float(v) for v in xs if v is not None]


# ------------------------------------------------------------ the Gaussians

def _derivs(x, a: np.ndarray):
    """id_derivs, a 0-based (IRAF's a[k] is a[k-1])."""
    na = a.size
    y = f32(a[0] + f32(a[1] * x))
    dyda = np.zeros(na, f32)
    dyda[0] = f32(1)
    dyda[1] = x
    for i in range(4, na, 3):
        sig = f32(a[3] * a[i + 2])
        arg = f32(f32(f32(x - a[2]) - a[i + 1]) / sig)
        if abs(arg) < f32(7):
            ex = f32(math.exp(float(f32(f32(-(arg * arg)) / f32(2)))))
        else:
            ex = f32(0)
        fac = f32(f32(a[i] * ex) * arg)
        y = f32(y + f32(a[i] * ex))
        dyda[2] = f32(dyda[2] + f32(fac / sig))
        dyda[3] = f32(dyda[3] + f32(f32(fac * arg) / a[3]))
        dyda[i] = ex
        dyda[i + 1] = f32(fac / sig)
        dyda[i + 2] = f32(f32(fac * arg) / a[i + 2])
    return y, dyda


def _mr_eval(xs, ys, flags, params):
    nfit = len(flags)
    a = np.zeros((nfit, nfit), f32)
    delta = np.zeros(nfit, f32)
    chisq = f32(0)
    for x, y in zip(xs, ys, strict=True):
        ymod, dydp = _derivs(x, params)
        dy = f32(y - ymod)
        for j in range(nfit):
            dj = dydp[flags[j]]
            delta[j] = f32(delta[j] + f32(dy * dj))
            for k in range(j + 1):
                a[j, k] = f32(a[j, k] + f32(dj * dydp[flags[k]]))
        chisq = f32(chisq + f32(dy * dy))
    for j in range(1, nfit):
        for k in range(j):
            a[k, j] = a[j, k]
    return a, delta, chisq


class _Marquardt:
    """id_mr_solve: one step a call, the last good curvature kept between calls."""

    def __init__(self, x, y, flags):
        self.x, self.y, self.flags = x, y, flags
        self.new = None

    def step(self, params, mr, chisq):
        from . import llsq

        nfit = len(self.flags)
        if mr < 0:
            self.new = params.copy()
            self.a2, self.delta2, chisq = _mr_eval(self.x, self.y, self.flags, self.new)
            mr = f32(.001)
        a1 = self.a2.copy()
        for i in range(nfit):
            a1[i, i] = f32(self.a2[i, i] * f32(f32(1) + mr))
        flat = a1.flatten(order="F")
        delta1 = self.delta2.copy()
        llsq.hfti(flat, nfit, nfit, nfit, delta1, nfit, 1, 1e-10)
        for i in range(nfit):
            self.new[self.flags[i]] = f32(params[self.flags[i]] + delta1[i])
        a1, delta1, chisq1 = _mr_eval(self.x, self.y, self.flags, self.new)
        if chisq1 < chisq:
            mr = max(EPSILONR, f32(f32(.1) * mr))
            chisq = chisq1
            self.a2, self.delta2 = a1, delta1
            params[:] = self.new
        else:
            mr = f32(f32(10) * mr)
        return mr, chisq


def _dofit1(bkgfit: int, posfit: int, sigfit: int, x, y, a: np.ndarray, nlines: int):
    """id_dofit1: steps until chi-squared stops falling by 1 three times, and one
    more undamped."""
    flags = []
    if bkgfit == 1:
        flags += [0, 1]
    flags += [3 * i + 1 for i in range(1, nlines + 1)]
    if posfit == 2:
        flags.append(2)
    elif posfit == 3:
        flags.append(2)
        flags += [3 * i + 2 for i in range(1, nlines + 1)]
    if sigfit == 2:
        flags.append(3)
    elif sigfit == 3:
        flags.append(3)
        flags += [3 * i + 3 for i in range(1, nlines + 1)]
    solver = _Marquardt(x, y, np.array(flags, np.int64))
    mr = f32(-1)
    chisq = f32(0)
    calm = 0
    chi2 = f32(MAX_REAL)
    while True:
        mr, chisq = solver.step(a, mr, chisq)
        calm = 0 if f32(chi2 - chisq) > f32(1) else calm + 1
        chi2 = chisq
        if calm == 3:
            break
    _, chisq = solver.step(a, f32(0), chisq)
    return chisq


def mr_dofit(x, y, y1, dy, xg, yg, sg):
    """id_mr_dofit (0, 3, 3, ...): the background held, then the positions and
    widths freed by steps."""
    ng = len(xg)
    a = np.zeros(4 + 3 * ng, f32)
    a[0], a[1], a[2], a[3] = y1, dy, xg[0], sg[0]
    for i in range(1, ng + 1):
        j = 3 * i + 1
        a[j] = yg[i - 1]
        a[j + 1] = f32(xg[i - 1] - a[2])
        a[j + 2] = f32(sg[i - 1] / a[3])
    for pos, sig in ((1, 2), (2, 2), (3, 2), (3, 3)):
        _dofit1(0, pos, sig, x, y, a, ng)
    out_x, out_y, out_s = [], [], []
    for i in range(1, ng + 1):
        j = 3 * i + 1
        out_y.append(a[j])
        out_x.append(f32(a[j + 1] + a[2]))
        out_s.append(f32(abs(f32(a[j + 2] * a[3]))))
    return a[0], a[1], out_x, out_y, out_s


def model(x, xg, yg, sg) -> np.float32:
    """id_model."""
    y = f32(0)
    for xc, yc, sc in zip(xg, yg, sg, strict=True):
        arg = f32(f32(x - xc) / sc)
        if abs(arg) < f32(7):
            y = f32(y + f32(yc * f32(math.exp(float(f32(f32(-(arg * arg)) / f32(2)))))))
    return y


def gcenter1d(x, data, width, ftype, radius, threshold, ag=None, bg=None):
    """gcenter1d: Gaussian centres of the features near x (logical pixels), and the
    fitting region and fit; RvidlinesError as IRAF's errors."""
    npts = data.size
    for v in x:
        if is_indef(v) or v < 1 or v > npts:
            raise RvidlinesError("Invalid starting values")
    xr = [f32(v) for v in x]
    width, radius = f32(width), f32(radius)
    wid = max(width, f32(3))
    rad = max(f32(2), radius)
    c, d = min(xr), max(xr)
    half = f32(wid / f32(2))
    x1 = int(max(f32(1), f32(f32(f32(c - half) - rad) - wid)))
    x2 = int(min(f32(npts), f32(f32(f32(f32(d + half) + rad) + wid) + f32(1))))
    seg = data[x1 - 1:x2]
    if f32(seg.max() - seg.min()) < f32(threshold):
        raise RvidlinesError("Data range below threshold")
    x1 = int(max(f32(1), f32(f32(c - half) - rad)))
    x2 = int(min(f32(npts), f32(f32(f32(d + half) + rad) + f32(1))))
    xa = nint(c)
    ya = data[xa - 1]
    xb = nint(d)
    yb = data[xb - 1]
    if ftype == GEMISSION:
        for i in range(xa, x1 - 1, -1):
            if data[i - 1] < ya:
                xa, ya = i, data[i - 1]
        for i in range(xb, x2 + 1):
            if data[i - 1] < yb:
                xb, yb = i, data[i - 1]
    elif ftype == GABSORPTION:
        for i in range(xa, x1 - 1, -1):
            if data[i - 1] > ya:
                xa, ya = i, data[i - 1]
        for i in range(xb, x2 + 1):
            if data[i - 1] > yb:
                xb, yb = i, data[i - 1]
    else:
        raise RvidlinesError("Unknown feature type")
    if ag is None or bg is None:
        if xa == xb:
            raise RvidlinesError("Can't determine background")
        bg = f32(f32(yb - ya) / f32(xb - xa))
        ag = f32(ya - f32(bg * f32(xa)))
    xg = list(xr)
    yg = [f32(f32(data[nint(v) - 1] - ag) - f32(bg * v)) for v in xr]
    sg = [f32(width / f32(6))] * len(xr)
    xfit = np.arange(x1, x2 + 1).astype(f32)
    ag, bg, xg, yg, sg = mr_dofit(xfit, data[x1 - 1:x2], f32(ag), f32(bg), xg, yg, sg)
    for v, g in zip(xr, xg, strict=True):
        if abs(f32(v - g)) > radius:
            raise RvidlinesError("Error radius exceeded")
    return xg, yg, sg, ag, bg, x1, x2


# ---------------------------------------------------------------- the session

class RvidlinesSession:
    """id_identify with ID_TASK = RVIDLINES, on one image."""

    def __init__(self, source: Source, *, coordlist: str = "", database: str = "database",
                 match: float = 10.0, maxfeatures: int = 50, zwidth: float = 100.0,
                 ftype: str = "absorption", fwidth: float = 4.0, cradius: float = 5.0,
                 threshold: float = 0.0, minsep: float = 2.0, logfile: str = "logfile",
                 autowrite: bool = False, observatory: str = "kpno",
                 keywords: dict | None = None, sysid: str = "harwood") -> None:
        self.src = source
        self.image = source.image
        self.database = database
        self.coordlist = ""
        self.ll: list[tuple[float, str | None]] | None = None
        self.match = float(f32(match))
        self.maxfeatures = int(maxfeatures)
        self.zwidth = float(f32(zwidth))
        self.ftype = strdic(ftype, FTYPES)
        self.fwidth = float(f32(fwidth))
        self.cradius = float(f32(cradius))
        self.threshold = float(f32(threshold))
        self.minsep = float(f32(minsep))
        self.logfile = logfile
        self.autowrite = autowrite
        self.observatory = observatory
        self.keywords = {"date_obs": "DATE-OBS", "ut": "UT", "ra": "RA", "dec": "DEC",
                         "epoch": "EPOCH", **(keywords or {})}
        self.sysid = sysid
        self.labels = 1
        self.gt = GTools()
        self.gt.set_type("line")
        self.features: list[Feature] = []
        #: ID_NALLOC: what the arrays were last allocated for. :add does not
        #: change it, so the next feature added clears the labels past it.
        self.nalloc = 0
        self.current = 0
        self.shift = 0.0
        self.redshift = 0.0
        self.rmsred = 0.0
        self.zhelio = 0.0
        self.newfeatures = self.newcv = self.newdb = self.newgraph = False
        self.saved: list[Saved] = []
        self.line = tuple(source.line)
        self.ap = (1, 1)
        self.section = ""
        self.stdout = self.stderr = ""
        self._new = ""
        self.state = "keys"
        self.prompt = ""
        self.done = False
        self.pending = ""
        self._corner = (0.0, 0.0)
        self._window = (0.0, 1.0, 0.0, 1.0)
        self._errcode: str | None = None
        self._dt: dict | None = None        #: ID_DT, the database file open
        self._warned = False
        self._label: str | None = None      #: id_identify's local `label`
        self._zval = 0.0
        self._blend: list = []
        self.overlays: list = []
        self.graphs: list[Graph] = []
        self.nframes = 0                    #: the graphs IRAF would have drawn so far
        self._batch_graph = False
        self.sh = None
        self.data = np.zeros(0, f32)
        self.npts = 0
        self.fitdata = np.zeros(0)
        self._mapll(coordlist)

    # ------------------------------------------------------------- output

    def _print(self, text: str) -> None:
        self.stdout += text
        self._new += text

    def _eprint(self, text: str) -> None:
        self.stderr += text
        self._new += text

    def take(self) -> str:
        new, self._new = self._new, ""
        return new

    def _warn(self, message: str) -> None:
        """erract (EA_WARN), the error left as errcode."""
        self._eprint(f"Warning: {message}\n")

    # --------------------------------------------------------- line list

    def _mapll(self, name: str) -> None:
        """id_mapll."""
        from .rvsao import Scan

        self.ll = None
        self.coordlist = "".join(str(name).split())
        if not self.coordlist:
            return
        try:
            text = Path(self.coordlist).read_text(encoding="utf-8", errors="replace")
        except OSError:
            self._warn(f"Cannot open file ({self.coordlist})")
            return
        lines = []
        for row in text.splitlines():
            s = Scan(row)
            value = s.d()
            if value is None or s.n != 1:
                continue
            lines.append((value, _skip_label(row[s.ip:])))
        self.ll = lines or None

    # ---------------------------------------------------- the coordinates

    @property
    def un(self):
        return self.sh.un

    def fitpt(self, pix: float) -> float:
        """id_fitpt: the spectrum's coordinate (no dispersion fit in rvidlines)."""
        return self.sh.lw(float(pix)) + self.shift

    def fit_to_pix(self, coord: float) -> float | None:
        fd = self.fitdata
        n = self.npts
        if fd[0] < fd[n - 1]:
            if coord < fd[0] or coord > fd[n - 1]:
                return None
            i = 1
            while coord > fd[i - 1]:
                i += 1
            if fd[i - 1] == coord:
                return float(i)
            pix, dx = i - 0.5, 1.0
            while dx > .01:
                dx /= 2
                pix = pix + dx if self.fitpt(pix) < coord else pix - dx
        else:
            if coord < fd[n - 1] or coord > fd[0]:
                return None
            i = 1
            while coord < fd[i - 1]:
                i += 1
            if fd[i - 1] == coord:
                return float(i)
            pix, dx = i - 0.5, 1.0
            while dx > .01:
                dx /= 2
                pix = pix - dx if self.fitpt(pix) < coord else pix + dx
        return pix

    def zval(self, x: float, xref: float) -> float:
        """id_zval: the redshift of x against xref, in the spectrum's units."""
        un = self.un
        y, yref = x, xref
        if un.log:
            y, yref = 10.0 ** y, 10.0 ** yref
        if un.inverse:
            y, yref = 1.0 / y, 1.0 / yref
        if un.kind == unitsmod.WAVE:
            self._zval = (y - yref) / yref
        elif un.kind in (unitsmod.FREQ, unitsmod.ENERGY):
            self._zval = (yref - y) / y
        elif un.kind == unitsmod.VEL:
            y = math.sqrt((1 + y) / (1 - y))
            yref = math.sqrt((1 + yref) / (1 - yref))
            self._zval = (y - yref) / yref
        elif un.kind == unitsmod.DOP:
            y, yref = y + 1, yref + 1
            self._zval = (y - yref) / yref
        return self._zval

    def zshift(self, x: float, direction: int) -> float:
        """id_zshiftd: to rest (0) or from rest (1) by the redshift."""
        un = self.un
        z = self.redshift
        y = x
        if un.log:
            y = 10.0 ** y
        if un.inverse:
            y = 1.0 / y
        if un.kind == unitsmod.WAVE:
            y = y / (1 + z) if direction == 0 else y * (1 + z)
        elif un.kind in (unitsmod.FREQ, unitsmod.ENERGY):
            y = y * (1 + z) if direction == 0 else y / (1 + z)
        elif un.kind == unitsmod.VEL:
            y = math.sqrt((1 + y) / (1 - y))
            y = y / (1 + z) if direction == 0 else y * (1 + z)
            y = y ** 2
            y = (y - 1) / (y + 1)
        elif un.kind == unitsmod.DOP:
            # IRAF adds the 1 twice
            y = y + 1
            y = (y + 1) / (1 + z) - 1 if direction == 0 else (y + 1) * (1 + z) - 1
        if un.inverse:
            y = 1.0 / y
        if un.log:
            y = math.log10(y)
        return y

    def _zshiftr(self, x: float, direction: int) -> float:
        return float(f32(self.zshift(float(f32(x)), direction)))

    # ------------------------------------------------------ the spectrum

    def _gdata(self) -> None:
        """id_gdata: the line's spectrum, its title, the heliocentric correction."""
        from . import shdr

        sh = self.src.open(self.line)
        self.sh = sh
        self.ap = (sh.ap, self.line[1])
        self.npts = sh.sn
        self.data = np.asarray(sh.y, dtype=f32)
        self.section = self._dbsection(self.image, self.ap)
        self.gt.title = f"rvidlines {self.image}{self.section}\n{sh.title}"
        self.gt.xlabel, self.gt.xunits = sh.label, sh.units
        vhelio, _ = self._vhelio(None)
        self.zhelio = vhelio / VLIGHT
        self.newgraph = self.newcv = True
        del shdr

    def _fitdata(self) -> None:
        """id_fitdata: SX, the coordinates as reals."""
        self.fitdata = np.asarray(self.sh.x, dtype=f32).astype(float)
        if self.shift != 0:
            self.fitdata = self.fitdata + self.shift

    def _fitfeatures(self) -> None:
        for f in self.features:
            f.fit = self.fitpt(f.pix)

    def _vhelio(self, log: list | None) -> tuple[float, float]:
        """id_vhelio: the heliocentric correction and HJD of the image's header; its
        failure said once a run, 0 then. With `log`, the observatory's lines for it."""
        from . import observatory as obsmod
        from . import rvcorrect
        from .rvsao import Header

        try:
            head = Header(self.src.img.header)
            code = (head.string("OBSERVAT") or self.observatory).strip()
            site = obsmod.find(code)
            if site is None:
                raise RvidlinesError(f"Observatory parameters for `{code}' not found")
            k = self.keywords
            dtext = head.string(k["date_obs"])
            if dtext is None:
                raise RvidlinesError(f"Image header parameter not found ({k['date_obs']})")
            got = rvcorrect.dtm_decode(dtext)
            if got is None:
                raise RvidlinesError("Error in date string")
            year, month, day, ut = got
            utext = head.string(k["ut"])
            if utext is None:
                raise RvidlinesError(f"Image header parameter not found ({k['ut']})")
            got = rvcorrect.dtm_decode(utext)
            if got is not None and got[3] is not None:
                ut = got[3]
            elif got is None:
                ut = head.d(k["ut"], None)
                if ut is None:
                    raise RvidlinesError("Error in UT keyword")
            values = []
            for key in ("ra", "dec", "epoch"):
                if head.string(k[key]) is None:
                    raise RvidlinesError(f"Image header parameter not found ({k[key]})")
                values.append(head.d(k[key], 0.0))
            ra, dec, ep = values
            hjd, vrot, vbar, vorb, _ = rvcorrect.rvcorrect(
                ra, dec, ep, year, month, day, ut, site, rvcorrect.Solar())
            if log is not None:
                log.append(rvcorrect.obslog(site.code, "RVIDLINES"))
            return vrot + vbar + vorb, hjd
        except (RvidlinesError, ValueError) as error:
            if not self._warned:
                self._eprint("Warning: Can't compute heliocentric velocity\n")
                self._warn(str(error))
                self._warned = True
            return 0.0, 0.0
        finally:
            self._errcode = None        # "This IFERR is to clear errcode."

    # ---------------------------------------------------- the features

    def _center(self, x: float | None, width: float, ftype: int, interactive: bool):
        """id_center: center1d for emission and absorption, a Gaussian else."""
        if is_indef(x):
            if ftype in (GEMISSION, GABSORPTION):
                self._errcode = "Invalid starting values"
            return None
        if ftype in (EMISSION, ABSORPTION):
            return center1d(float(x), self.data, float(f32(width)), FTYPES[ftype - 1],
                            self.cradius, self.threshold)
        if ftype in (GEMISSION, GABSORPTION):
            try:
                xg, yg, sg, ag, bg, x1, x2 = gcenter1d([x], self.data, width, ftype,
                                                       self.cradius, self.threshold)
            except RvidlinesError as error:
                self._errcode = str(error)
                return None
            self._errcode = None
            if interactive:
                self._draw_fit(xg, yg, sg, ag, bg, x1, x2)
            return float(xg[0])
        return None

    def _draw_fit(self, xg, yg, sg, ag, bg, x1, x2) -> None:
        """id_gcenter's drawing: the fit dashed, the background dotted, over the graph
        in hand (and kept with it, for the record of what was drawn)."""
        xs, ys = [], []
        pix = f32(x1)
        while pix <= f32(x2):
            xs.append(self.fitpt(float(pix)))
            ys.append(float(f32(model(pix, xg, yg, sg) + ag + f32(bg * pix))))
            pix = f32(pix + f32(.1))
        ends = [float(x1), float(x2)]
        drawn = [(np.array(xs), np.array(ys), "fit"),
                 (np.array([self.fitpt(p) for p in ends]),
                  np.array([float(f32(ag + f32(bg * f32(p)))) for p in ends]), "background")]
        self.overlays.extend(drawn)
        if self.graphs:
            self.graphs[-1].overlays.extend(drawn)

    def _peak(self, pix: float) -> float:
        d = self.data
        c = nint(pix)
        lo = max(1, nint(pix - self.fwidth))
        hi = min(self.npts, nint(pix + self.fwidth))
        return float(f32(d[c - 1] - f32(f32(d[lo - 1] + d[hi - 1]) / f32(2))))

    def _newfeature(self, pix, fit, user, wt, width, ftype, label) -> None:
        if is_indef(pix):
            return
        delta, current = MAX_REAL, 0
        for i, f in enumerate(self.features, 1):
            if abs(pix - f.pix) < delta:
                delta, current = abs(pix - f.pix), i
        new = Feature(pix, fit, user, wt, float(f32(width)), ftype, label)
        if delta >= self.minsep:
            if self.nalloc < len(self.features) + 1:
                # realloc and aclri of the 20 label pointers past the old size
                for f in self.features[self.nalloc:self.nalloc + 20]:
                    f.label = None
                self.nalloc += 20
            k = len(self.features) + 1
            while k > 1 and pix < self.features[k - 2].pix:
                k -= 1
            self.features.insert(k - 1, new)
            current = k
            self.newfeatures = True
        elif abs(fit - user) < abs(self.features[current - 1].fit
                                   - self.features[current - 1].user):
            self.features[current - 1] = new
            self.newfeatures = True
        self.current = current

    def _match(self, value: float, out: float, label: str | None):
        """id_match: the list's nearest coordinate to value at rest within match;
        out and label left as they are when none is near enough."""
        if self.ll is None:
            return self.zshift(value, 0), None
        zin = self.zshift(value, 0)
        deltamin = MAX_REAL
        for coord, name in self.ll:
            delta = abs(zin - coord)
            if delta < deltamin:
                deltamin = delta
                if deltamin <= self.match:
                    out, label = coord, name
        return out, label

    def _nearest(self, x: float) -> None:
        if not self.features:
            self.current = 0
            return
        self.current = 1
        delta = abs(self.features[0].fit - x)
        for i, f in enumerate(self.features[1:], 2):
            if abs(f.fit - x) < delta:
                self.current, delta = i, abs(f.fit - x)

    def _delete(self, i: int) -> None:
        del self.features[i - 1]
        self.newfeatures = True

    def _velocity(self, interactive: bool) -> None:
        """id_velocity."""
        sumz = sumw = 0.0
        n = 0
        use = [f for f in self.features if not is_indef(f.user) and f.wts != 0.]
        for f in use:
            z = self.zval(f.fit, f.user)
            sumz += f.wts * z
            sumw += f.wts
            n += 1
        if sumw <= 0.:
            return
        zhelio = self.zhelio
        sumz /= sumw
        sumz2 = 0.0
        for f in use:
            z = self.zval(f.fit, f.user)
            sumz2 += f.wts * (z - sumz) ** 2
        sumz2 = math.sqrt(sumz2 / sumw) if sumz2 > 0. else 0.
        zerr = sumz2
        if n > 1:
            zerr = zerr / math.sqrt(n - 1.)
        if interactive:
            v = (sumz + zhelio) * VLIGHT
            verr = zerr * VLIGHT
            which = ("Vobs", "Zobs") if zhelio == 0 else ("Vhelio", "Zhelio")
            self._print(f"{self.image}{self.section}: Lines={n:3d}, {which[0]}="
                        f"{_fmt(v, 'g', 5)} ({_fmt(verr, 'g', 5)}), {which[1]}="
                        f"{_fmt(sumz + zhelio, 'g', 5)} ({_fmt(zerr, 'g', 5)})\n")
        self.redshift = sumz
        self.rmsred = sumz2
        self.zhelio = zhelio

    def _linelist(self) -> None:
        """id_linelist: the list's lines at the redshift, centred, the maxfeatures
        strongest kept."""
        if self.ll is None:
            return
        found: list[list] = []
        lastpix = 0
        minval = MAX_REAL
        nextpix = 0
        fit1 = min(self.fitdata[0], self.fitdata[self.npts - 1])
        fit2 = max(self.fitdata[0], self.fitdata[self.npts - 1])
        for coord, label in self.ll:
            user = self.zshift(coord, 1)
            if user < fit1:
                continue
            if user > fit2:
                break
            pix = self._center(self.fit_to_pix(user), self.fwidth, self.ftype, False)
            if is_indef(pix):
                continue
            fit = self.fitpt(pix)
            diff = abs(fit - user)
            if diff > self.match:
                continue
            if lastpix > 0 and abs(pix - found[lastpix - 1][0]) < float(f32(.01)):
                prev = found[lastpix - 1]
                if diff < abs(prev[1] - prev[2]):
                    found[lastpix - 1] = [pix, fit, self.zshift(user, 0), label]
                continue
            peak = abs(self._peak(pix))
            if len(found) < self.maxfeatures:
                found.append([pix, self.fitpt(pix), self.zshift(user, 0), label])
                if peak < minval:
                    nextpix, minval = len(found), peak
                lastpix = len(found)
            elif peak > minval:
                found[nextpix - 1] = [pix, self.fitpt(pix), self.zshift(user, 0), label]
                lastpix = nextpix
                minval = MAX_REAL
                for i, entry in enumerate(found, 1):
                    peak = abs(self._peak(entry[0]))
                    if peak < minval:
                        nextpix, minval = i, peak
        cursave = self.current
        for i, (pix, fit, user, label) in enumerate(found, 1):
            self._newfeature(pix, fit, user, 1.0, self.fwidth, self.ftype, label)
            if i == 1:
                cursave = self.current
        self.current = cursave

    # ------------------------------------------------------ the database

    def _dbsection(self, name: str, ap) -> str:
        from . import shdr

        if self.src.format == shdr.ND:
            if name != self.image:
                return ""
            if self.src.ldim == 2:
                return f"[*,{ap[0]}]" if self.src.laxis == 1 else f"[{ap[0]},*]"
            if self.src.ldim == 3:
                return {1: f"[*,{ap[0]},{ap[1]}]", 2: f"[{ap[0]},*,{ap[1]}]",
                        3: f"[{ap[0]},{ap[1]},*]"}[self.src.laxis]
            return ""
        return f" - Ap {ap[0]}"

    def _dtremap(self, name: str, mode: str) -> dict:
        """dtremap: the same database file kept open, its index of records as it was
        first read -- a record written since is not found until another file has been
        opened; opened to append, a file has no index at all."""
        fname = f"id{name}"
        dt = self._dt
        if dt is not None and (dt["dname"] != self.database or dt["fname"] != fname):
            self._dt = dt = None
        if dt is not None:
            if mode != dt["mode"]:
                if mode == "r" and not dt["path"].is_file():
                    self._dt = None
                    raise RvidlinesError(f"Cannot open file ({dt['path']})")
                dt["mode"] = mode
            return dt
        db = Path(self.database)
        if not db.is_dir() and mode == "a":
            if "." in self.database:
                raise RvidlinesError("Periods not allowed in database directory name")
            try:
                db.mkdir(parents=True)
            except OSError as error:
                raise RvidlinesError("Can't make database directory") from error
        path = db / fname if db.is_dir() else db
        index: dict = {}
        if mode == "r":
            if not path.is_file():
                raise RvidlinesError(f"Cannot open file ({path})")
            for rec in read_records(path):
                index[rec["key"]] = rec
        self._dt = {"dname": self.database, "fname": fname, "mode": mode, "path": path,
                    "index": index}
        return self._dt

    def _dbread(self, name: str, ap, add: bool, verbose: bool) -> None:
        """id_dbread; RvidlinesError when the record is not there."""
        from . import shdr

        dt = self._dtremap(name, "r")
        self.section = self._dbsection(name, ap)
        key = f"identify {name}{self.section}"
        record = dt["index"].get(key)
        if record is None:
            raise RvidlinesError(f"Entry not found: {key}")
        rows = record.get("features", [])
        if add:
            for row in rows:
                feature = self._row(row)
                k = len(self.features) + 1
                while k > 1 and feature.pix < self.features[k - 2].pix:
                    k -= 1
                self.features.insert(k - 1, feature)
        else:
            if self.src.format in (shdr.ES, shdr.MS):
                self.sh.aplow[0] = _real(record, "aplow")
                self.sh.aphigh[0] = _real(record, "aphigh")
            self.features = [self._row(row) for row in rows]
            self.nalloc = len(rows)
            self.shift = _real(record, "shift") or 0.0
            self.redshift = _real(record, "redshift") or 0.0
            self.rmsred = _real(record, "redshift_rms") or 0.0
        if self.features:
            self.newgraph = self.newfeatures = True
            self.current = 1
        else:
            self.current = 0
        if verbose:
            self._print(f"identify {name}{self.section}\n")

    def _row(self, row: str) -> Feature:
        from .rvsao import Scan

        s = Scan(row)
        pix, fit, user = s.d(), s.d(), s.d()
        fwidth = s.d()
        ftype = s.d()
        wts = s.d()
        n = s.n
        label = _skip_label(row[s.ip:]) if n >= 6 else None
        f = Feature(pix, fit, INDEFD if is_indef(user) else user,
                    1.0 if wts is None else wts,
                    float(f32(fwidth)) if fwidth is not None else self.fwidth,
                    int(ftype) if ftype is not None else self.ftype, label)
        if n < 5:
            f.fwidth, f.ftype = self.fwidth, self.ftype
        elif n < 6:
            f.wts = 1.
        return f

    def _dbwrite(self, name: str, ap) -> None:
        from . import shdr

        dt = self._dtremap(name, "a")
        self.section = self._dbsection(name, ap)
        sh = self.sh
        out = [f"# {iraffmt.cnvtime()}\n", f"begin\tidentify {name}{self.section}\n",
               f"\tid\t{name}\n", "\ttask\tidentify\n",
               f"\timage\t{self.image}{self.section}\n"]
        if self.src.format in (shdr.ES, shdr.MS):
            out += [f"\taperture\t{self.ap[0]}\n",
                    f"\taplow\t{_realg(sh.aplow[0])}\n",
                    f"\taphigh\t{_realg(sh.aphigh[0])}\n"]
        out.append(f"\tfeatures\t{len(self.features)}\n")
        for f in self.features:
            out.append(f"\t    {_fmt(f.pix, 'f', 2, 10)} {_fmt(f.fit, 'g', 8, 10)} "
                       f"{_fmt(f.user, 'g', 8, 10)} {_fmt(f.fwidth, 'f', 1, 5, False)} "
                       f"{f.ftype} {int(f.wts)} {f.label or ''}\n")
        if self.shift != 0.:
            out.append(f"\tshift\t{_fmt(self.shift, 'g', None)}\n")
        if self.redshift != 0.:
            out.append(f"\tredshift\t{_fmt(self.redshift, 'g', None)}\n")
            out.append(f"\tredshift_rms\t{_fmt(self.rmsred, 'g', None)}\n")
        out.append("\n")
        with open(dt["path"], "a", encoding="utf-8") as fd:
            fd.write("".join(out))
        self.newfeatures = self.newcv = self.newdb = False

    # ---------------------------------------------------- saved lines

    def _sid(self) -> None:
        """id_saveid: this line kept, in its place if it was kept before."""
        i = next((k for k, kept in enumerate(self.saved) if kept.line == self.line),
                 len(self.saved))
        old = self.saved[i] if i < len(self.saved) else None
        features = copy.deepcopy(self.features) if self.features else \
            (old.features if old is not None else [])
        entry = Saved(self.line, self.ap, features, len(self.features), self.shift,
                      self.redshift, self.rmsred, self.zhelio, self.current,
                      self.newfeatures, self.newcv, self.newdb,
                      len(self.features) if self.features else
                      (old.nalloc if old is not None else 0))
        if old is None:
            self.saved.append(entry)
        else:
            self.saved[i] = entry

    def _gid(self, line) -> bool:
        """id_gid: what was kept of a line back; the redshift only with a fit."""
        for kept in self.saved:
            if kept.line == tuple(line):
                break
        else:
            return False
        if kept.nfeatures > 0:
            self.features = copy.deepcopy(kept.features[:kept.nfeatures])
            self.nalloc = kept.nalloc
            self.newfeatures = kept.newfeatures
            self.current = kept.current
            self.newdb = kept.newdb
        self.line = kept.line
        self.ap = kept.ap
        return True

    # ------------------------------------------------------------- log

    def _log_text(self, file_log: list) -> str:
        """id_log for rvidlines, with the observatory's lines first (to `file_log`)."""
        if not self.features:
            return ""
        self._velocity(False)
        z, zrms, zhelio = self.redshift, self.rmsred, self.zhelio
        v = z * VLIGHT
        head: list = []
        vhelio, hjd = self._vhelio(head)
        file_log.extend(head)
        sh = self.sh
        out = [f"\n{iraffmt.cnvtime()}\n",
               f"Features identified in image {self.image}{self.section}: {sh.title}\n",
               f"{'Measured':>10} {'User':>10} {'Residual':>10} {'Velocity':>10} "
               f"{'Residual':>10} {'Wt':>5} Label\n"]
        rms = 0.0
        nrms = 0
        for f in self.features:
            measured = self.zshift(f.fit, 0)
            row = f"{_fmt(measured, 'g', 8, 10)} "
            if is_indef(f.user):
                row += " ".join([_fmt(None, 'g', 8, 10)] * 4) + " "
            else:
                resid = measured - f.user
                if f.wts > 0.:
                    rms += resid ** 2
                    nrms += 1
                verr = self.zval(f.fit, f.user) * VLIGHT
                row += (f"{_fmt(f.user, 'g', 8, 10)} {_fmt(resid, 'g', 4, 10)} "
                        f"{_fmt(verr + vhelio, 'g', 8, 10)} {_fmt(verr - v, 'g', 4, 10)} ")
            row += f"{_fmt(f.wts, 'f', None, 4)} {f.label or ''}\n"
            out.append(row)
        if nrms > 1:
            out.append(f"Wavelength RMS = {_fmt(math.sqrt(rms / nrms), 'g', 6)}\n")
            out.append(f"Velocity RMS = {_fmt(zrms * VLIGHT, 'g', 5, 8)}\n")
        zerr = zrms
        if nrms > 1:
            zerr = zerr / math.sqrt(nrms - 1.)
        v = z * VLIGHT
        verr = zerr * VLIGHT
        who = f"{self.image} {self.ap[0]:3d} : "
        out.append("\n")
        out.append(f"{who}Zobs     = {_fmt(z, 'g', 5, 10)},    "
                   f"Mean err = {_fmt(zerr, 'g', 5, 10)},    Lines = {nrms:3d}\n")
        out.append(f"{who}Vobs     = {_fmt(v, 'g', 5, 8)} km/s, "
                   f"Mean err = {_fmt(verr, 'g', 5, 8)} km/s, Lines = {nrms:3d}\n")
        if zhelio != 0.:
            out.append(f"{who}Zhelio   = {_fmt(z + zhelio, 'g', 5, 10)},    "
                       f"Mean err = {_fmt(zerr, 'g', 5, 8)} km/s, Lines = {nrms:3d}\n")
            out.append(f"{who}Vhelio   = {_fmt(v + vhelio, 'g', 5, 8)} km/s, "
                       f"Mean err = {_fmt(verr, 'g', 5, 8)} km/s, Lines = {nrms:3d}\n")
            out.append(f"{who}HJD      = {_fmt(hjd, 'g', None)}\n")
        out.append("\n")
        return "".join(out)

    def _log(self, file: str | None) -> None:
        """id_log to a file (appended) or, with None, to the standard output."""
        head: list = []
        text = self._log_text(head)
        if not text:
            return
        if file is None:
            self._print("".join(head) + text)
            return
        with open(file, "a", encoding="utf-8") as fd:
            fd.write("".join(head) + text)

    def _show_text(self) -> str:
        lines = [self.sysid, f"image {self.image}", f"nsum {self.src.nsum[0]}"]
        if 1 <= self.ftype <= 4:
            lines.append(f"ftype {FTYPES[self.ftype - 1]}")
        lines += [f"labels {self._labels_name()}", f"maxfeatures {self.maxfeatures}",
                  f"match {_fmt(self.match, 'g', None, double=False)}",
                  f"zwidth {_fmt(self.zwidth, 'g', None, double=False)}",
                  f"fwidth {_fmt(self.fwidth, 'g', None, double=False)}",
                  f"database {self.database}", f"coordlist {self.coordlist}",
                  f"cradius {_fmt(self.cradius, 'g', None, double=False)}",
                  f"threshold {_fmt(self.threshold, 'g', None, double=False)}",
                  f"minsep {_fmt(self.minsep, 'g', None, double=False)}"]
        return "\n".join(lines) + "\n"

    def _labels_name(self) -> str:
        return LABELS[self.labels - 1] if 2 <= self.labels <= 6 else "none"

    # ------------------------------------------------------------ the run

    def start(self) -> None:
        """id_identify up to the first key: the spectrum, its record, and the 'r' it
        starts with."""
        self._gdata()
        try:
            self._dbread(self.image, self.ap, False, True)
            self.newdb = False
        except RvidlinesError:
            if self.features:
                self.newdb = True
        self._fitdata()
        self._errcode = None
        self.gtype = PAN
        self.all = 0
        self.last = self.current
        self.newline = self.line
        self.newfeatures = self.newcv = False
        self._wx, self._wy = 0.0, None
        self.state = "keys"
        self._key("r", 0.0, 0.0, "")

    def key(self, key: str, x: float = 0.0, y: float = 0.0, rest: str = "") -> None:
        """One cursor read: a key and where, or the colon command's text."""
        if self.done:
            return
        x, y = float(f32(x)), float(f32(y))
        if self.state == "blend":
            self._blend_key(key, x, y)
            return
        if self.state in ("background1", "background2"):
            self._background(x, y)
            return
        if self.state != "keys":
            return
        if self.pending:
            self._window_key(key, x, y)
            return
        self._key(key, x, y, rest)

    def _key(self, key: str, x: float, y: float, rest: str) -> None:
        # clgcur's own error handling clears errcode: an error is said again
        # after its key only
        self._errcode = None
        self._wx, self._wy = x, y
        self.prfeature = True
        if self.all != 0:
            self.all = (self.all + 1) % 3
        beep = False
        if key == "?":
            self._print(HELP + "\n")
        elif key == ":":
            text = rest.strip()
            if text.startswith("/"):
                out, err, redraw = self.gt.colon(text, self._window)
                self._print(out)
                self._eprint(err)
                self.newgraph = self.newgraph or redraw
            else:
                self._colon(rest)
        elif key == " ":
            pass
        elif key == ".":
            if not self.features:
                beep = True
            else:
                self._nearest(x)
        elif key == "-":
            if self.current == 1:
                beep = True
            else:
                self.current -= 1
        elif key in "+n":
            if self.current == len(self.features):
                beep = True
            else:
                self.current += 1
        elif key == "a":
            self.all = 1
        elif key == "b":
            self._blend = [self.fit_to_pix(x)]
            self._print("mark other components (exit with 'q'):")
            self.state = "blend"
            return
        elif key == "c":
            beep = self._centre_key(x)
        elif key == "d":
            if self.all != 0:
                self.features = []
                self.current = 0
                self.newfeatures = self.newgraph = True
            elif not self.features:
                beep = True
            else:
                self._nearest(x)
                self._delete(self.current)
                self.current = min(len(self.features), self.current)
                self.last = 0
        elif key == "f":
            self._velocity(True)
            self.prfeature = False
        elif key in "gsx":
            beep = True
        elif key == "i":
            self.shift = self.redshift = 0.
            self.newcv = True
            self.features = []
            self.current = 0
            self.newfeatures = self.newgraph = True
        elif key == "j":
            self.newline = self._step(-1)
        elif key == "k":
            self.newline = self._step(1)
        elif key == "l":
            self._velocity(False)
            self._linelist()
            if self.newfeatures:
                self._velocity(False)
                self.newgraph = True
        elif key == "m":
            pix = self._center(self.fit_to_pix(x), self.fwidth, self.ftype, True)
            if is_indef(pix):
                beep = True
            else:
                fit = self.fitpt(pix)
                self._newfeature(pix, fit, fit, 1.0, self.fwidth, self.ftype, None)
                self._ask_feature(self.current, "mark")
                return
        elif key == "o":
            self._ask("line", f"Line/Column/Band ({self.line[0]} {self.line[1]}): ")
            return
        elif key == "p":
            if self.gtype != PAN:
                self.gtype, self.newgraph = PAN, True
        elif key == "q":
            self._finish()
            return
        elif key == "r":
            self.newgraph = True
        elif key == "t":
            if self.current < 1:
                beep = True
            else:
                pix = self.fit_to_pix(x)
                if pix is None:
                    beep = True
                else:
                    f = self.features[self.current - 1]
                    f.pix, f.fit = pix, self.fitpt(pix)
                    self.newfeatures = True
        elif key == "u":
            if not self.features:
                beep = True
            else:
                self._ask_feature(self.current, "user")
                return
        elif key == "w":
            self.pending = "window"
            self._print("window:")
            return
        elif key == "y":
            self._peaks()
        elif key == "z":
            if not self.features:
                beep = True
            else:
                if self.gtype == PAN:
                    self.newgraph = True
                self.gtype = ZOOM
                self._nearest(x)
        elif key == "I":
            self._print("Interrupt\n")
            self.done = True
            self.aborted = True
            return
        else:
            beep = True
        if beep:
            self._print("\a")
        self._tail()

    aborted = False

    def _step(self, sign: int) -> tuple[int, int]:
        maxline, nsum = self.src.maxline, self.src.nsum
        first, second = self.line[0] + sign * nsum[0], self.newline[1]
        if first < 1 or first > maxline[0]:
            first -= sign * maxline[0]
            second = self.line[1] + sign * nsum[1]
            if second < 1 or second > maxline[1]:
                second -= sign * maxline[1]
        return (first, second)

    def _centre_key(self, x: float) -> bool:
        if self.all != 0:
            i = 0
            while i < len(self.features):
                f = self.features[i]
                f.fwidth = self.fwidth
                pix = self._center(f.pix, f.fwidth, f.ftype, False)
                if not is_indef(pix):
                    f.pix = pix
                    f.fit = self.fitpt(pix)
                    i += 1
                else:
                    self._delete(i + 1)
            self.newfeatures = True
            return False
        if not self.features:
            return True
        self._nearest(x)
        f = self.features[self.current - 1]
        pix = self._center(f.pix, self.fwidth, f.ftype, False)
        if not is_indef(pix):
            f.pix, f.fwidth = pix, self.fwidth
            f.fit = self.fitpt(pix)
            self.newfeatures = True
        else:
            self._print("Centering failed\n")
            self.prfeature = False
        return False

    def _peaks(self) -> None:
        data = self.data
        if self.ftype in (ABSORPTION, GABSORPTION):
            peaks = find_peaks(data, -1., int(self.minsep), 0, self.maxfeatures,
                               float(data.max()))
        else:
            peaks = find_peaks(data, 0., int(self.minsep), 0, self.maxfeatures,
                               float(data.min()))
        peaks = [float(f32(p)) for p in peaks]
        keep = [all(abs(p - f.pix) >= self.minsep for f in self.features) for p in peaks]
        for p, ok in zip(peaks, keep, strict=True):
            if not ok:
                continue
            pix = self._center(p, self.fwidth, self.ftype, False)
            if is_indef(pix):
                continue
            fit = self.fitpt(pix)
            if self.ll is None:
                user, self._label = self.zshift(fit, 0), None
            else:
                user, self._label = self._match(fit, INDEFD, self._label)
            self._newfeature(pix, fit, user, 1.0, self.fwidth, self.ftype, self._label)

    # ----------------------------------------------------- prompts

    def _ask(self, state: str, prompt: str) -> None:
        self.state, self.prompt = state, prompt
        self._print(prompt)

    def _ask_feature(self, index: int, state: str) -> None:
        """The prompt of m, b and u: pixel, observed, at rest, (rest label)."""
        f = self.features[index - 1]
        if state != "user":
            f.user = INDEFD
            f.user, f.label = self._match(f.fit, f.user, f.label)
        text = f"{_fmt(f.pix, 'f', 2, 10)} {_fmt(f.fit, 'g', 8, 10)} "
        if self.redshift != 0.:
            text += f"{_fmt(self.zshift(f.fit, 0), 'g', 8, 10)} "
        text += f"({_fmt(f.user, 'g', 8, 10)} {f.label or ''}): "
        self._label = f.label
        self._ask(state, text)

    def answer(self, text: str | None) -> None:
        """What a prompt read: None at the end of the input."""
        state, self.state, self.prompt = self.state, "keys", ""
        if state in ("mark", "user", "component"):
            f = self.features[self.current - 1]
            value, rest, n = _scan(text)
            if n > 0:
                f.user = value
                if state == "user":
                    self.newfeatures = True
                else:
                    f.user, f.label = self._match(self.zshift(value, 1), f.user, f.label)
            if n > 1:
                f.label = _skip_label(rest)
            if state == "user":
                self._ask("weight", f"Weight ({_fmt(f.wts, 'g', None)}): ")
                return
            if state == "component":
                self._next_component()
                return
        elif state == "weight":
            value, _, n = _scan(text)
            if n > 0:
                self.features[self.current - 1].wts = value
        elif state == "line":
            from .rvsao import Scan

            if text is not None:
                s = Scan(text)
                j = s.i() if hasattr(s, "i") else None
                if j is not None:
                    if j < 1 or j > self.src.maxline[0]:
                        self._print("\a")
                        self._tail()
                        return
                    first = j
                    j2 = s.i()
                    second = self.newline[1]
                    if j2 is not None:
                        if j2 < 1 or j2 > self.src.maxline[1]:
                            self._print("\a")
                            self.newline = (first, self.newline[1])
                            self._tail()
                            return
                        second = j2
                    self.newline = (first, second)
        elif state == "logq":
            self._logq = _bool(text, True)
            self._after_log()
            return
        elif state == "dbq":
            self._dbq = _bool(text, True)
            self._after_db()
            return
        self._tail()

    # -------------------------------------------------------- b, deblend

    def _blend_key(self, key: str, x: float, y: float) -> None:
        if key == "q":
            self._print("mark two background points: ")
            self.state = "background1"
            return
        self._blend.append(self.fit_to_pix(x))
        if len(self._blend) == 10:
            self._print("mark two background points: ")
            self.state = "background1"

    def _background(self, x: float, y: float) -> None:
        if self.state == "background1":
            self._bk1 = (x, y)
            self.state = "background2"
            return
        self.state = "keys"
        (wx, wy), (wx2, wy2) = self._bk1, (x, y)
        self._wx, self._wy = wx2, wy2
        xa = self.fit_to_pix(wx)
        xb = self.fit_to_pix(wx2)
        ftype = {EMISSION: GEMISSION, ABSORPTION: GABSORPTION}.get(self.ftype, self.ftype)
        ag = bg = None
        if not (is_indef(xa) or is_indef(xb)):
            ag, bg = f32(xa), f32(xb)
            if not _fp_equalr(ag, bg):
                bg = f32(f32(f32(wy2) - f32(wy)) / f32(bg - ag))
                ag = f32(f32(wy) - f32(bg * ag))
            else:
                ag = bg = None
        try:
            xg, yg, sg, ag, bg, x1, x2 = gcenter1d(self._blend, self.data, self.fwidth,
                                                   ftype, self.cradius, self.threshold,
                                                   ag, bg)
        except RvidlinesError as error:
            self._warn(str(error))
            self._errcode = str(error)
            self.prfeature = False
            self._tail()
            return
        self._errcode = None
        self._draw_fit(xg, yg, sg, ag, bg, x1, x2)
        self._components = [float(v) for v in xg]
        self._component_type = ftype
        self.prfeature = True
        self._next_component()

    def _next_component(self) -> None:
        if not self._components:
            self._tail()
            return
        pix = self._components.pop(0)
        fit = self.fitpt(pix)
        self._newfeature(pix, fit, fit, 1.0, self.fwidth, self._component_type, None)
        self._ask_feature(self.current, "component")

    # ------------------------------------------------------- colon

    def _colon(self, text: str) -> None:
        words = text.split()
        cmd = words[0] if words else ""
        value = words[1] if len(words) > 1 else None
        command = strdic(cmd, CMDS)
        name = CMDS[command - 1] if command else ""

        def number(word):
            from .rvsao import Scan

            return Scan(word).d() if word is not None else None

        if name == "show":
            if value is None:
                self._print(self._show_text())
            else:
                self._append(value, self._show_text())
        elif name == "features":
            if value is None:
                self._log(None)
            else:
                try:
                    self._log(value)
                except OSError:
                    self._warn(f"Cannot open file ({value})")
                    self.prfeature = False
        elif name == "image":
            if value is None:
                self._print(f"image {self.image}\n")
            else:
                self._print(":image is not ported: run rvidlines on the other image\n")
            self.prfeature = False
        elif name == "nsum":
            n1 = number(value)
            if n1 is None:
                self._print(f"nsum {self.src.nsum[0]} {self.src.nsum[1]}\n")
                self.prfeature = False
            else:
                n2 = number(words[2]) if len(words) > 2 else None
                self.src.nsum = [int(n1), int(n2) if n2 is not None else self.src.nsum[1]]
        elif name == "database":
            if value is None:
                self._print(f"database {self.database}\n")
                self.prfeature = False
            else:
                self.database = value
                self.newdb = True
        elif name in ("read", "write", "add"):
            self.prfeature = False
            target, ap = self.image, list(self.ap)
            if value is not None:
                target = value
                for i, word in enumerate(words[2:4]):
                    n = number(word)
                    if n is None:
                        break
                    ap[i] = int(n)
            try:
                if name == "write":
                    self._dbwrite(target, ap)
                else:
                    self._dbread(target, ap, name == "add", True)
                self._errcode = None
            except RvidlinesError as error:
                self._warn(str(error))
                self._errcode = str(error)
        elif name == "coordlist":
            if value is None:
                self._print(f"coordlist {self.coordlist}\n")
                self.prfeature = False
            else:
                self._mapll(value)
        elif name in ("match", "minsep", "zwidth", "fwidth", "cradius", "threshold"):
            n = number(value)
            if n is None:
                self._print(f"{name} {_fmt(getattr(self, name), 'g', None, double=False)}\n")
                self.prfeature = False
            else:
                setattr(self, name, float(f32(n)))
                if name == "zwidth" and self.gtype == ZOOM:
                    self.newgraph = True
        elif name == "maxfeatures":
            n = number(value)
            if n is None:
                self._print(f"maxfeatures {self.maxfeatures}\n")
                self.prfeature = False
            else:
                self.maxfeatures = int(n)
        elif name == "labels":
            if value is None:
                self._print(f"labels {self._labels_name()}\n")
                self.prfeature = False
            else:
                self.labels = strdic(value, LABELS)
        elif name == "ftype":
            if value is None:
                if 1 <= self.ftype <= 4:
                    self._print(f"ftype {FTYPES[self.ftype - 1]}\n")
                self.prfeature = False
            else:
                self.ftype = strdic(value, FTYPES)
        else:
            self._print("Unrecognized or ambiguous command\a")
            self.prfeature = False

    def _append(self, file: str, text: str) -> None:
        try:
            with open(file, "a", encoding="utf-8") as fd:
                fd.write(text)
        except OSError:
            self._warn(f"Cannot open file ({file})")
            self.prfeature = False

    # ------------------------------------------------------- the window

    def _window_key(self, key: str, x: float, y: float) -> None:
        if self.pending == "window" and key == "e":
            self.pending, self._corner = "again", (x, y)
            self._print("again:")
            return
        if self.pending == "again":
            redraw = self.gt.window2(self._corner, (x, y), self._window)
        else:
            said, redraw = self.gt.window1(key, x, y, self._window)
            self._print(said)
        self.pending = ""
        self.newgraph = self.newgraph or redraw
        self.prfeature = True
        self._tail()

    # ------------------------------------------------------ after a key

    def _tail(self) -> None:
        """newkey_: what the loop does after each key."""
        if self.newfeatures or self.newcv:
            self.newdb = True
        if self.newline != self.line:
            self._sid()
            self.line = self.newline
            self._gdata()
            if not self._gid(self.newline):
                try:
                    self._dbread(self.image, self.ap, False, False)
                    self.newdb = self.newfeatures = False
                except RvidlinesError:
                    if self.features:
                        self.newdb = True
            self.newcv = self.newgraph = True
            self._wy = None
        if self.newcv:
            self._fitdata()
            self._errcode = None
            self._fitfeatures()
            self.newcv = False
        if self.gtype == ZOOM and self.last != self.current:
            self.newgraph = True
        if self.newgraph:
            self.nframes += 1
            self.overlays = []              # gclear: a new frame drops the fits drawn
            if self._batch_graph:
                self.graphs.append(self.graph())
            self.newgraph = False
        if self.current > 0 and self._errcode is None and self.prfeature:
            self._print(self._status(self.features[self.current - 1]))
        if self._errcode is not None:
            self._warn(self._errcode)
        self.last = self.current

    def _status(self, f: Feature) -> str:
        if is_indef(f.user):
            shift = None
        else:
            shift = self.zval(f.fit, f.user) - self.redshift
            if abs(shift) < float(f32(.01)):
                shift = shift * VLIGHT
        return (f"{_fmt(f.pix, 'f', 2, 10)} {_fmt(f.fit, 'g', 8, 10)} "
                f"{_fmt(self.zshift(f.fit, 0), 'g', 8, 10)} {_fmt(f.user, 'g', 8, 10)} "
                f"{_fmt(shift, 'g', 3, 10)} {f.label or ''}")

    # ------------------------------------------------------- the end

    def _finish(self) -> None:
        """After the loop: the log, then the database, asked unless autowrite."""
        cmd = "".join(str(self.logfile).split())
        self._logq = bool(cmd)
        if self._logq and not self.autowrite:
            self._ask("logq", "Write velocity data to the logfile (yes)? ")
            return
        self._after_log()

    def _after_log(self) -> None:
        cmd = "".join(str(self.logfile).split())
        if self._logq:
            try:
                if not self.saved:
                    self._log(cmd)
                else:
                    self._sid()
                    for kept in list(self.saved):
                        self._gid(kept.line)
                        self.section = self._dbsection(self.image, self.ap)
                        self._log(cmd)
            except OSError as error:
                self._warn(str(error))
        self._dbq = self.newdb or any(k.newdb for k in self.saved)
        if self._dbq and not self.autowrite:
            self._ask("dbq", "Write feature data to the database (yes)? ")
            return
        self._after_db()

    def _after_db(self) -> None:
        if self._dbq and (self.newdb or any(k.newdb for k in self.saved)):
            here = self.line
            if self.newdb:
                self._dbwrite(self.image, self.ap)
            for kept in list(self.saved):
                if kept.newdb and kept.line != here:
                    self._gid(kept.line)
                    self._dbwrite(self.image, self.ap)
        self.done = True

    # ----------------------------------------------------------- the graph

    def graph(self) -> Graph:
        """id_graph1 (pan) or id_graph2 (zoom)."""
        gt = self.gt
        x = np.asarray(self.fitdata, dtype=f32)
        y = self.data
        n = self.npts
        differs = ""
        if self.gtype == ZOOM and self.current < 1:
            # IRAF zooms on FIT(id,0), the word before the features, and takes the
            # y range from before the data: a window around nothing. The whole
            # spectrum instead.
            differs = "zoom with no feature"
        if self.gtype == ZOOM and self.current > 0:
            xmin = f32(f32(self.features[self.current - 1].fit) - f32(f32(self.zwidth) / 2))
            xmax = f32(f32(self.features[self.current - 1].fit) + f32(f32(self.zwidth) / 2))
            inside = np.nonzero((x >= xmin) & (x <= xmax))[0]
            seg = y[inside[0]:inside[-1] + 1] if inside.size else y
            ymin, ymax = f32(seg.min()), f32(seg.max())
            dy = f32(ymax - ymin)
            window = (float(xmin), float(xmax), float(f32(ymin - f32(f32(.2) * dy))),
                      float(f32(ymax + f32(f32(.2) * dy))))
        else:
            xmin, xmax = min(x[0], x[n - 1]), max(x[0], x[n - 1])
            ymin, ymax = f32(y.min()), f32(y.max())
            dy = f32(ymax - ymin)
            window = gt.swind((float(xmin), float(xmax)),
                              (float(f32(ymin - f32(f32(.2) * dy))),
                               float(f32(ymax + f32(f32(.2) * dy)))))
        subtitle, rest = "", None
        if self.redshift != 0.:
            z = self.redshift + self.zhelio
            which = ("Vobs", "Zobs") if self.zhelio == 0. else ("Vhelio", "Zhelio")
            subtitle = (f"{which[0]} = {_fmt(z * VLIGHT, 'g', 5)}, "
                        f"{which[1]} = {_fmt(z, 'g', 5)}")
            rest = (self._zshiftr(window[0], 0), self._zshiftr(window[1], 0))
        self._window = window
        ticks = []
        for i, f in enumerate(self.features, 1):
            if not min(window[:2]) <= f.fit <= max(window[:2]):
                continue
            pix = max(1, min(int(f.pix), self.npts - 1))
            pair = float(y[pix - 1]), float(y[pix])
            upward = f.ftype in (EMISSION, GEMISSION)
            ticks.append(Tick(float(f.fit), max(pair) if upward else min(pair), upward,
                              self._mark_label(i, f)))
        title = [line for line in gt.title_block()]
        sx, sy = gt.on_screen(x.astype(float), y.astype(float))
        return Graph("\n".join(title), subtitle, gt.label("x"), window, sx, sy, ticks, rest,
                     [], gt.label("y"), DRAWN.get(gt.type, "line"), gt.mark,
                     gt.logs(), differs)

    def _mark_label(self, number: int, f: Feature) -> str:
        if self.labels == 2:
            return str(number)
        if self.labels == 3:
            return iraffmt.printf(float(f.pix), "f", 2, double=True)
        coord = "" if is_indef(f.user) else iraffmt.printf(float(f.user), "f", 4,
                                                           double=True)
        if self.labels == 4:
            return coord
        if self.labels == 5:
            return f.label or ""
        if self.labels == 6:
            if coord:
                return f"{coord} {f.label}" if f.label else coord
            return f.label or ""
        return ""

    # ------------------------------------------------------------- a whole run

    def run_commands(self, cursor: str, answers: str = "") -> None:
        """A cursor file (`x y wcs key [command]` a line) and the lines the prompts
        read, as IRAF takes them from the terminal."""
        lines = iter(cursor.splitlines()) if isinstance(cursor, str) else cursor
        replies = iter(answers.splitlines()) if isinstance(answers, str) else answers

        def next_cursor():
            for line in lines:
                words = cursorfile.words(line, 4)
                if len(words) >= 4 and not line.lstrip().startswith("#"):
                    return words
            return None

        self._batch_graph = True
        self.start()
        while not self.done:
            if self.state not in ("keys", "blend", "background1", "background2"):
                self.answer(next(replies, None))
                continue
            words = next_cursor()
            if words is None:
                if self.state == "blend":
                    self._print("mark two background points: ")
                    self.state = "background1"
                    continue
                if self.state in ("background1", "background2"):
                    self.key("", self._wx, self._wy or 0.0)
                    continue
                self.pending = ""
                self._finish()
                continue
            x, y, key = float(words[0]), float(words[1]), words[3].replace("\\040", " ")
            if key.startswith(":") and self.state == "keys":
                rest = key[1:] + " " + (words[4] if len(words) > 4 else "")
                self.key(":", rest=rest.strip())
            else:
                self.key(key, x, y)


def _fp_equalr(a, b) -> bool:
    from . import shdr

    return shdr.iraffmt_fp_equal(float(a), float(b))


def _real(record: dict, key: str):
    """dtgetr: the field as a real, None when it is not there."""
    text = record.get(key)
    if text is None:
        return None
    value = iraffmt.ctod(str(text).split()[0]) if str(text).split() else None
    return None if value is None else float(f32(value))


def _realg(value) -> str:
    if value is None or is_indef(value):
        return "INDEF"
    return iraffmt.printf(float(f32(value)), "g", None)


def read_records(path: Path) -> list[dict]:
    """The records of a database file: their key, fields and feature rows."""
    records: list[dict] = []
    rec: dict | None = None
    want = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if want > 0 and rec is not None:
            rec["features"].append(line)
            want -= 1
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if line.startswith("begin"):
            rec = {"key": line[5:].strip(), "features": []}
            records.append(rec)
            continue
        if rec is None:
            continue
        words = stripped.split(None, 1)
        name = words[0]
        if name == "features":
            try:
                want = int(words[1]) if len(words) > 1 else 0
            except ValueError:
                want = 0
            continue
        rec[name] = words[1] if len(words) > 1 else ""
    return records
