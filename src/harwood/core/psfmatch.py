"""IRAF's psfmatch (images.immatch), batch mode.

The convolution kernel that turns the input image's point spread function
into the reference's, the ratio of their Fourier transforms:

- image: from objects in both images. Each object's data region (dnx by dny)
  is cut from the reference and the input, its background (fitted outside the
  central pnx by pny) subtracted, apodized, weighted by its flux and summed;
  the two sums are transformed together (rg_pfget).
- psf: from psf images of the two (rg_psfget).
- kernel: read from a kernel image (rg_kget).

The ratio is filtered (rg_pfilter): a cosine bell, or the low-signal
frequencies replaced by a Gaussian model fitted to the rest (replace), or the
whole of it modelled (model); its amplitude is clipped at the flux ratio, the
zero frequency set to it; transformed back, cut to pnx by pny and normalized.
The input is convolved with it (rg_pconvolve).

Every operation is ported from the C that f2c makes of IRAF's SPP (the mix of
single precision arithmetic and double precision intrinsics included), so the
kernel and the matched image are IRAF's to the bit. IRAF's quirks are kept
where the numbers depend on them: rg_pdivfft works in place on the transform
it reads (the rows beyond the centre read values it has already replaced);
rg_pcolsum sums the box transposed (right for a square box); rg_pgelim's
pivot search tests the wrong element; rg_preplace takes the amplitude of the
first column from the first row to the last but one; a numbers background is
a median one (PM_NUMBER == PM_BMEDIAN); the flux weights are each object's
flux times the first object's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import xregister as X
from .jit import jit

f32 = np.float32
INDEFR = f32(1.6e38)
HALFPI = f32(1.5707963267948966192)
MAX_NREGIONS = 100
BACKGROUNDS = ("none", "mean", "median", "plane")


class PsfmatchError(ValueError):
    pass


class OffImage(PsfmatchError):
    """imgs2r out of bounds: the centring box of an object off the image."""


def _dic(word: str, choices) -> str | None:
    """strdic: the choice the word names, abbreviations allowed."""
    w = word.strip().lower()
    if not w:
        return None
    hits = [c for c in choices if c.startswith(w)]
    if w in choices:
        return w
    return hits[0] if len(hits) == 1 else None


def background_kind(text: str) -> tuple[str, bool]:
    """rg_psets (BSTRING): the background function and whether the text was
    numbers. A pair of numbers sets PM_NUMBER, which is PM_BMEDIAN's value:
    IRAF fits a median (sic). Anything else leaves the median of rg_pinit."""
    kind = _dic(text, BACKGROUNDS)
    if kind:
        return kind, False
    words = text.split()
    try:
        float(words[0])
        float(words[1])
        return "median", True
    except (IndexError, ValueError):
        return "median", False


@dataclass
class PM:
    convolution: str = "image"
    dnx: int = 31
    dny: int = 31
    pnx: int = 15
    pny: int = 15
    center: bool = True
    background: str = "median"
    loreject: float | None = None
    hireject: float | None = None
    apodize: float = 0.0
    fluxratio: float | None = None          # the user's; None for INDEF
    filter: str = "replace"
    sx1: float | None = None
    sx2: float | None = None
    sy1: float | None = None
    sy2: float | None = None
    radsym: bool = False
    threshold: float = 0.2
    normfactor: float | None = 1.0
    # state
    regions: list = field(default_factory=list)
    reffft: np.ndarray | None = None
    imfft: np.ndarray | None = None
    fft: np.ndarray | None = None
    conv: np.ndarray | None = None
    nxfft: int = 0
    nyfft: int = 0
    knx: int = 0
    kny: int = 0
    ratio: np.float32 = INDEFR

    def __post_init__(self):
        for k in ("dnx", "dny", "pnx", "pny"):
            v = getattr(self, k)
            setattr(self, k, v + 1 if v % 2 == 0 else v)

    def free(self):
        self.reffft = self.imfft = self.fft = self.conv = None


def _lo(v):
    return None if v is None else f32(v)


# ------------------------------------------------------------ the objects

def _awvg_mean(v) -> np.float32:
    s = 0.0
    for a in v:
        s += float(a)
    return f32(s / v.size)


def _pcenter(v):
    """rg_pcenter: the centroid of the points above the mean, 0-based."""
    cont = _awvg_mean(v)
    sum1 = f32(0)
    sum2 = f32(0)
    for i in range(v.size):
        if v[i] > cont:
            d = f32(v[i] - cont)
            sum1 = f32(sum1 + f32(f32(i) * d))
            sum2 = f32(sum2 + d)
    if sum2 == 0:
        return None
    return f32(sum1 / sum2)


def pcntr(data, ndim: int, xstart, ystart, boxsize: int):
    """rg_pcntr: the marginal centroid in a box, moved once if it moved."""
    nlines_img, ncols = data.shape
    half = (boxsize - 1) // 2
    xinit = f32(xstart)
    if ndim == 1:
        yinit = f32(1)
        nrows = 1
    else:
        yinit = f32(ystart)
        nrows = nlines_img
    tries = 0
    while True:
        x1 = int(f32(max(f32(xinit - f32(half)), f32(1)) + f32(0.5)))
        x2 = int(f32(min(f32(xinit + f32(half)), f32(ncols)) + f32(0.5)))
        y1 = int(f32(max(f32(yinit - f32(half)), f32(1)) + f32(0.5)))
        y2 = int(f32(min(f32(yinit + f32(half)), f32(nrows)) + f32(0.5)))
        if x1 > ncols or x2 < 1 or y1 > nrows or y2 < 1:
            raise OffImage("Attempt to access pixels out of bounds")
        nx = x2 - x1 + 1
        ny = y2 - y1 + 1
        buf = np.asarray(data[y1 - 1:y2, x1 - 1:x2], dtype=f32)
        row = np.zeros(nx, dtype=f32)
        for i in range(ny):
            row = (row + buf[i]).astype(f32)
        xc = _pcenter(row)
        if ndim == 1:
            yc = f32(1)
        else:
            # rg_pcolsum: col[j] += v[i,j] of v[nx,ny], the box transposed.
            flat = buf.ravel()
            col = np.zeros(max(nx, ny), dtype=f32)
            for i in range(ny):
                for j in range(nx):
                    k = i + j * nx
                    col[j] = f32(col[j] + (flat[k] if k < flat.size else f32(0)))
            yc = _pcenter(col[:ny])
        if xc is None or yc is None:
            return xinit, yinit
        xc = f32(xc + f32(x1))
        yc = f32(yc + f32(y1))
        tries += 1
        if tries == 1:
            if abs(f32(xc - xinit)) > 1 or abs(f32(yc - yinit)) > 1:
                xinit, yinit = xc, yc
        else:
            return xc, yc


def _region(pm: PM, data, ndim, x, y):
    if pm.center:
        xc, yc = pcntr(data, ndim, x, y, max(pm.pnx, pm.pny))
    else:
        xc, yc = f32(x), f32(y)
    nlines, ncols = data.shape
    x1 = int(f32(xc - f32(pm.dnx // 2)))
    x2 = x1 + pm.dnx - 1
    if ndim == 1:
        y1 = y2 = 1
    else:
        y1 = int(f32(yc - f32(pm.dny // 2)))
        y2 = y1 + pm.dny - 1
    if x1 < 1 or x2 > ncols or y1 < 1 or y2 > (1 if ndim == 1 else nlines):
        return None
    return (x1, x2, y1, y2)


def _two_numbers(text: str):
    words = text.split()
    try:
        return f32(float(words[0])), f32(float(words[1]))
    except (IndexError, ValueError):
        return None


def regions_from_text(pm: PM, data, ndim, psfdata: str) -> bool:
    """rg_pgregions: psfdata itself an x y position. True if it was."""
    xy = _two_numbers(psfdata)
    if xy is None:
        return False
    r = _region(pm, data, ndim, *xy)
    pm.regions = [] if r is None else [r]
    return True


def regions_from_file(pm: PM, data, ndim, lines) -> None:
    """rg_prregions: x y per line, at most 100 objects kept. A line without
    two numbers is skipped (IRAF's gargr hands back the last number it read
    instead -- the y of the line before, or 0). An object whose centring box
    is off the image is an error inside rg_pregions' iferr: no objects at
    all."""
    pm.regions = []
    try:
        _read_regions(pm, data, ndim, lines)
    except OffImage:
        pm.regions = []


def _read_regions(pm, data, ndim, lines):
    for line in lines:
        if len(pm.regions) >= MAX_NREGIONS:
            break
        words = line.split()
        if ndim == 1 and len(words) == 1:
            words = words + ["1"]
        xy = _two_numbers(" ".join(words))
        if xy is None:
            continue
        r = _region(pm, data, ndim, *xy)
        if r is not None:
            pm.regions.append(r)


# ------------------------------------------------------------ background

def _border(buf, pnx, pny):
    """rg_border: the data region less its central pnx by pny."""
    ny, nx = buf.shape
    nborder = nx * ny - pnx * pny
    if nborder <= 0:
        return np.zeros(0, dtype=f32)
    if nborder >= nx * ny:
        return buf.ravel().copy()
    wx = (nx - pnx) // 2
    wy = (ny - pny) // 2
    parts = [buf[:wy].ravel()]
    for j in range(wy, ny - wy):
        parts.append(buf[j, :wx])
        parts.append(buf[j, nx - wx:])
    parts.append(buf[ny - wy:].ravel())
    return np.concatenate(parts).astype(f32)[:nborder]


def pscale(pm: PM, data, nx, ny, pnx, pny):
    """rg_pscale: (zero, x slope, y slope) of the background."""
    lo, hi = pm.loreject, pm.hireject
    if pm.background == "mean":
        n, zero = X._znsum(data, lo, hi)
        return [f32(0) if n <= 0 else zero, f32(0), f32(0)]
    if pm.background == "median":
        if data.size == 0:
            return [f32(0)] * 3
        n, zero = X._znmedian(data, lo, hi)
        return [f32(0) if n <= 0 else zero, f32(0), f32(0)]
    if pm.background == "plane":
        c = X._slope(data, nx, ny, (nx - pnx) // 2, lo, hi, wyborder=(ny - pny) // 2)
        return [f32(0)] * 3 if c is None else c
    return [f32(0)] * 3


def _pnsum(data, pnx, pny):
    """rg_pnsum: the sum over the central pnx by pny, None for INDEF."""
    from .scombine import fp_equalr
    nlines, ncols = data.shape
    wx = (ncols - pnx) // 2
    wy = (nlines - pny) // 2
    s = f32(0)
    npts = 0
    for j in range(wy, nlines - wy):
        s = f32(s + X._asum(np.ascontiguousarray(data[j, wx:wx + pnx])))
        npts += pnx
    if npts <= 0 or fp_equalr(s, 0.0):
        return None
    return s


# ------------------------------------------------------------ transforms

@jit
def _fshift(f, nxfft, nyfft):
    """rg_fshift: (-1)**(i+j), the zero frequency to the centre."""
    nx = 2 * nxfft
    fac = np.float32(1.0)
    for j in range(nyfft):
        for i in range(0, nx, 2):
            f[j * nx + i] = fac * f[j * nx + i]
            f[j * nx + i + 1] = fac * f[j * nx + i + 1]
            fac = -fac
        fac = -fac


def _load(f, buf, nxfft, part):
    """rg_rload (part 0) / rg_iload (part 1)."""
    nl, nc = buf.shape
    fv = f.reshape(-1, 2 * nxfft)
    fv[:nl, part:2 * nc:2] = buf


def _forward(f, nxfft, nyfft):
    _fshift(f, nxfft, nyfft)
    X._fourn(f, nxfft, nyfft, 1 if nyfft == 1 else 2, 1)


def _at(f, nxr, i, j):
    """fft[i,j] (1-based) of a real array nxr wide."""
    return f[(j - 1) * nxr + i - 1]


def _ln(a, b):
    """log (sqrt (a ** 2 + b ** 2)), as f2c compiles it."""
    s = f32(f32(a * a) + f32(b * b))
    with np.errstate(divide="ignore"):
        return f32(math.log(math.sqrt(float(s)))) if s > 0 else f32(-np.inf)


def _ex(ln1, ln2):
    """exp ((4.0 * ln1 - ln2) / 3.0)."""
    t = f32(f32(f32(ln1 * f32(4)) - ln2) / f32(3))
    with np.errstate(over="ignore"):
        return f32(math.exp(float(t))) if np.isfinite(t) else (
            f32(np.inf) if t > 0 else f32(0))


def pg10f(f, nxr, nyfft):
    return _at(f, nxr, nxr // 2 + 1, nyfft // 2 + 1)


def pg20f(f, nxr, nyfft):
    xc, yc = nxr // 2 + 1, nyfft // 2 + 1
    with np.errstate(divide="ignore", invalid="ignore"):
        return f32(_at(f, nxr, xc, yc) / _at(f, nxr, xc + 1, yc))


def pg1norm(f, nxr, nyfft):
    """rg_pg1norm: the zero-frequency amplitude extrapolated from the two
    nearest frequencies in x and in y."""
    xc, yc = nxr // 2 + 1, nyfft // 2 + 1
    a = lambda i, j: _at(f, nxr, i, j)  # noqa: E731
    if nxr >= 8:
        ln1 = _ln(a(xc - 2, yc), a(xc - 1, yc))
        ln2 = _ln(a(xc - 4, yc), a(xc - 3, yc))
        cx = _ex(ln1, ln2)
    else:
        cx = f32(0)
    if nyfft >= 4:
        ln1 = _ln(a(xc, yc - 1), a(xc + 1, yc - 1))
        ln2 = _ln(a(xc, yc - 2), a(xc + 1, yc - 2))
        cy = _ex(ln1, ln2)
    else:
        cy = f32(0)
    if cx <= 0:
        return cy
    if cy <= 0:
        return cx
    return f32(f32(0.5) * f32(cx + cy))


def pg2norm(f, nxr, nyfft):
    """rg_pg2norm: the ratio of the two zero-frequency amplitudes of the
    jointly transformed pair, extrapolated as in rg_pg1norm."""
    xc, yc = nxr // 2 + 1, nyfft // 2 + 1
    a = lambda i, j: _at(f, nxr, i, j)  # noqa: E731
    h = f32(0.5)
    mh = f32(-0.5)
    if nxr >= 8:
        ln1r = _ln(f32(h * f32(a(xc + 2, yc) + a(xc - 2, yc))),
                   f32(h * f32(a(xc + 3, yc) - a(xc - 1, yc))))
        ln2r = _ln(f32(h * f32(a(xc + 4, yc) + a(xc - 4, yc))),
                   f32(h * f32(a(xc + 5, yc) - a(xc - 3, yc))))
        ln1i = _ln(f32(h * f32(a(xc + 3, yc) + a(xc - 1, yc))),
                   f32(mh * f32(a(xc + 2, yc) - a(xc - 2, yc))))
        ln2i = _ln(f32(h * f32(a(xc + 5, yc) + a(xc - 3, yc))),
                   f32(mh * f32(a(xc + 4, yc) - a(xc - 4, yc))))
        cxr = _ex(ln1r, ln2r)
        cxi = _ex(ln1i, ln2i)
    else:
        cxr = cxi = f32(0)
    if nyfft >= 4:
        ln1r = _ln(f32(h * f32(a(xc, yc + 1) + a(xc, yc - 1))),
                   f32(h * f32(a(xc + 1, yc + 1) - a(xc + 1, yc - 1))))
        ln2r = _ln(f32(h * f32(a(xc, yc + 2) + a(xc, yc - 2))),
                   f32(h * f32(a(xc + 1, yc + 2) - a(xc + 1, yc - 2))))
        ln1i = _ln(f32(h * f32(a(xc + 1, yc + 1) + a(xc + 1, yc - 1))),
                   f32(mh * f32(a(xc, yc + 1) - a(xc, yc - 1))))
        ln2i = _ln(f32(h * f32(a(xc + 1, yc + 2) + a(xc + 1, yc - 2))),
                   f32(mh * f32(a(xc, yc + 2) - a(xc, yc - 2))))
        cyr = _ex(ln1r, ln2r)
        cyi = _ex(ln1i, ln2i)
    else:
        cyr = cyi = f32(0)
    ampr = cyr if cxr <= 0 else (cxr if cyr <= 0 else f32(f32(0.5) * f32(cxr + cyr)))
    ampi = cyi if cxi <= 0 else (cxi if cyi <= 0 else f32(f32(0.5) * f32(cxi + cyi)))
    if ampi <= 0:
        return INDEFR
    return f32(ampr / ampi)


@jit
def _pdiv1(f, num, den, nx, i, j, k, m):
    """One term of rg_pdivfft: element (i,j) and its mirror (k,m), 1-based,
    of the packed pair f, split into num and den, their ratio into f."""
    c1 = np.float32(0.5)
    c2 = np.float32(-0.5)
    a = (j - 1) * nx + i - 1
    b = (m - 1) * nx + k - 1
    h1r = c1 * (f[a] + f[b])
    h1i = c1 * (f[a + 1] - f[b + 1])
    h2r = -c2 * (f[a + 1] + f[b + 1])
    h2i = c2 * (f[a] - f[b])
    num[a] = h1r
    num[a + 1] = h1i
    num[b] = h1r
    num[b + 1] = -h1i
    den[a] = h2r
    den[a + 1] = h2i
    den[b] = h2r
    den[b + 1] = -h2i
    d = h2r * h2r + h2i * h2i
    if d == np.float32(0.0):
        f[a] = np.float32(1.0)
        f[a + 1] = np.float32(0.0)
    else:
        f[a] = (h1r * h2r + h1i * h2i) / d
        f[a + 1] = (h1i * h2r - h2i * h1r) / d
    f[b] = f[a]
    f[b + 1] = -f[a + 1]


@jit
def pdivfft(f, num, den, nx, ny):
    """rg_pdivfft (fft1 and fft2 the same array, as IRAF calls it): the
    transforms of the two real functions packed in f into num and den, their
    ratio into f. nx is the row length in reals."""
    xcen = nx // 2 + 1
    ycen = ny // 2 + 1
    nxp2 = nx + 2
    nyp2 = ny + 2
    c1 = np.float32(0.5)
    c2 = np.float32(-0.5)
    zero = np.float32(0.0)
    cc = (ycen - 1) * nx + xcen - 1
    h1r = f[cc]
    h2r = f[cc + 1]
    num[cc] = h1r
    num[cc + 1] = zero
    den[cc] = h2r
    den[cc + 1] = zero
    f[cc] = h1r / h2r
    f[cc + 1] = zero
    h1r = c1 * (f[0] + f[0])
    h1i = zero
    h2r = -c2 * (f[1] + f[1])
    h2i = zero
    num[0] = h1r
    num[1] = h1i
    den[0] = h2r
    den[1] = h2i
    d = h2r * h2r + h2i * h2i
    if d == zero:
        f[0] = np.float32(1.0)
        f[1] = zero
    else:
        f[0] = (h1r * h2r + h1i * h2i) / d
        f[1] = (h1i * h2r - h2i * h1r) / d
    for i in range(3, xcen, 2):
        _pdiv1(f, num, den, nx, i, ycen, nxp2 - i, ycen)
    if ny < 2:
        return
    for i in range(3, xcen + 2, 2):
        _pdiv1(f, num, den, nx, i, 1, nxp2 - i, 1)
    for i in range(2, ycen):
        _pdiv1(f, num, den, nx, xcen, i, xcen, nyp2 - i)
    for i in range(2, ycen + 1):
        _pdiv1(f, num, den, nx, 1, i, 1, nyp2 - i)
    for j in range(2, ycen):
        for i in range(3, xcen, 2):
            _pdiv1(f, num, den, nx, i, j, nxp2 - i, nyp2 - j)
        for i in range(xcen + 2, nx + 1, 2):
            _pdiv1(f, num, den, nx, i, j, nxp2 - i, nyp2 - j)


@jit
def adivx(a, b, c, n):
    """adivx as f2c compiles it: libf2c's c_div, in double, per element."""
    for k in range(n):
        ar = np.float64(a[2 * k])
        ai = np.float64(a[2 * k + 1])
        br = np.float64(b[2 * k])
        bi = np.float64(b[2 * k + 1])
        abr = -br if br < 0.0 else br
        abi = -bi if bi < 0.0 else bi
        if abr <= abi:
            if abi == 0.0:
                c[2 * k] = np.float32(np.inf)
                c[2 * k + 1] = np.float32(np.inf)
                continue
            ratio = br / bi
            dd = bi * (1.0 + ratio * ratio)
            cr = (ar * ratio + ai) / dd
            ci = (ai * ratio - ar) / dd
        else:
            ratio = bi / br
            dd = br * (1.0 + ratio * ratio)
            cr = (ar + ai * ratio) / dd
            ci = (ai - ar * ratio) / dd
        c[2 * k] = np.float32(cr)
        c[2 * k + 1] = np.float32(ci)


def pnorm(f, nxfft, nyfft, norm):
    """rg_pnorm: the zero frequency set to the flux ratio."""
    k = nxfft + 2 * (nyfft // 2) * nxfft
    f[k] = f32(norm)
    f[k + 1] = f32(0)


# ------------------------------------------------------------ the filters

def pcosbell(f, nxfft, nyfft, sx1, sx2, sy1, sy2, radsym):
    xcen = nxfft // 2 + 1
    ycen = nyfft // 2 + 1
    fv = f.reshape(nyfft, 2 * nxfft)
    if not radsym:
        r1 = f32(0) if sy1 is None else f32(sy1)
        r2 = f32(nyfft - ycen + 1) if sy2 is None else f32(sy2)
        fac = f32(HALFPI / f32(r2 - r1))
        for j in range(1, nyfft + 1):
            r = f32(abs(ycen - j))
            if r >= r2:
                c2 = f32(0)
            elif r <= r1:
                c2 = f32(1)
            else:
                c = f32(math.cos(float(f32(f32(r - r1) * fac))))
                c2 = f32(c * c)
            fv[j - 1] = (fv[j - 1] * c2).astype(f32)
        r1 = f32(0) if sx1 is None else f32(sx1)
        r2 = f32(nxfft - xcen + 1) if sx2 is None else f32(sx2)
        fac = f32(HALFPI / f32(r2 - r1))
        for i in range(1, nxfft + 1):
            r = f32(abs(xcen - i))
            if r >= r2:
                c2 = f32(0)
            elif r <= r1:
                c2 = f32(1)
            else:
                c = f32(math.cos(float(f32(f32(r - r1) * fac))))
                c2 = f32(c * c)
            fv[:, 2 * i - 2] = (fv[:, 2 * i - 2] * c2).astype(f32)
            fv[:, 2 * i - 1] = (fv[:, 2 * i - 1] * c2).astype(f32)
        return
    if sx1 is None and sy1 is None:
        r1 = f32(0)
    elif sx1 is None:
        r1 = f32(sy1)
    elif sy1 is None:
        r1 = f32(sx1)
    else:
        r1 = f32(f32(f32(sx1) + f32(sy1)) / f32(2))
    if sx2 is None and sy2 is None:
        r2 = f32(f32(nxfft - xcen + 1 + nyfft - ycen + 1) / f32(2))
    elif sx2 is None:
        r2 = f32(sy2)
    elif sy2 is None:
        r2 = f32(sx2)
    else:
        r2 = f32(f32(f32(sx2) + f32(sy2)) / f32(2))
    fac = f32(HALFPI / f32(r2 - r1))
    for j in range(1, nyfft + 1):
        rj = f32((ycen - j) * (ycen - j))
        for i in range(1, nxfft + 1):
            r = f32(math.sqrt(float(f32(f32((i - xcen) * (i - xcen)) + rj))))
            if r >= r2:
                fv[j - 1, 2 * i - 2] = 0
                fv[j - 1, 2 * i - 1] = 0
            elif r > r1:
                c = f32(math.cos(float(f32(f32(r - r1) * fac))))
                fv[j - 1, 2 * i - 2] = f32(fv[j - 1, 2 * i - 2] * f32(c * c))
                c = f32(math.cos(float(f32(f32(r - r1) * fac))))
                fv[j - 1, 2 * i - 1] = f32(fv[j - 1, 2 * i - 1] * f32(c * c))


def _amp(a, b):
    """sqrt (a ** 2 + b ** 2) into a real."""
    return f32(math.sqrt(float(f32(f32(a * a) + f32(b * b)))))


@jit
def _gaussfit_sums(fft, div, nxfft, nyfft, divpeak, norm):
    xcen = nxfft // 2 + 1
    ycen = nyfft // 2 + 1
    s = np.zeros(13)
    for i in range(1, nxfft + 1):
        x = np.float64(i - xcen)
        yj = -ycen
        for j in range(2 * i - 1, 2 * nxfft * nyfft + 1, 2 * nxfft):
            yj += 1
            y = np.float64(yj)
            r1 = div[j - 1]
            r2 = div[j]
            dv = np.float32(math.sqrt(np.float64(r1 * r1 + r2 * r2)))
            if dv < divpeak:
                continue
            if i == xcen or yj == ycen:
                continue
            r1 = fft[j - 1]
            r2 = fft[j]
            dv = np.float32(math.sqrt(np.float64(r1 * r1 + r2 * r2)))
            if dv <= np.float32(0.0):
                continue
            z = math.log(np.float64(dv / norm))
            x2 = x * x
            y2 = y * y
            wt = 1.0 / math.sqrt(x2 + y2)
            xy = x * y
            x2w = x2 * wt
            y2w = y2 * wt
            xyw = xy * wt
            zw = z * wt
            xzw = x * zw
            yzw = y * zw
            s[0] += x2 * x2w
            s[1] += x2 * xyw
            s[2] += x2 * y2w
            s[3] += xy * y2w
            s[4] += y2 * y2w
            s[5] += x * xzw
            s[6] += x * yzw
            s[7] += y * yzw
            r1 = fft[j - 1]
            r2 = fft[j]
            wt = math.sqrt(np.float64(r1 * r1 + r2 * r2)) / np.float64(norm)
            z = math.atan2(np.float64(fft[j]), np.float64(fft[j - 1]))
            s[8] += x2 * wt
            s[9] += xy * wt
            s[10] += y2 * wt
            s[11] += x * z * wt
            s[12] += y * z * wt
    return s


def _pgelim(a, n):
    """rg_pgelim (Gauss-Jordan), a[i,j] = a[(i-1) + (j-1)*(n+1)]; the pivot
    search tests a[k,k] (sic), so it never swaps."""
    d1 = n + 1

    def ix(i, j):
        return (i - 1) + (j - 1) * d1

    for k in range(1, n + 1):
        den = a[ix(k, k)]
        if den == 0.0:
            for j in range(k + 1, n + 1):
                if a[ix(k, k)] != 0.0:
                    for i in range(k, n + 2):
                        a[ix(i, j)], a[ix(i, k)] = a[ix(i, k)], a[ix(i, j)]
                    den = a[ix(k, k)]
            if den == 0.0:
                continue
        for i in range(k, n + 2):
            a[ix(i, k)] = a[ix(i, k)] / den
        for j in range(1, n + 1):
            if j != k:
                den = a[ix(k, j)]
                for i in range(k, n + 2):
                    a[ix(i, j)] = a[ix(i, j)] - a[ix(i, k)] * den


def pgaussfit(fft, div, nxfft, nyfft, divpeak, norm):
    """rg_pgaussfit: log amplitude a1 x2 + a2 xy + a3 y2 and phase u x + v y,
    fitted where the divisor is above divpeak."""
    s = _gaussfit_sums(fft, div, nxfft, nyfft, f32(divpeak), f32(norm))
    sxxxx, sxxxy, sxxyy, sxyyy, syyyy, sxxz, sxyz, syyz, sxx, sxy, syy, sxz, syz = s
    m = [sxxxx, sxxxy, sxxyy, sxxz, sxxxy, sxxyy, sxyyy, sxyz, sxxyy, sxyyy, syyyy, syyz]
    _pgelim(m, 3)
    p = [f32(m[3]), f32(m[7]), f32(m[11])]
    m = [sxx, sxy, sxz, sxy, syy, syz]
    _pgelim(m, 2)
    return p + [f32(m[2]), f32(m[5])]


def _model_value(norm, a1, a2, a3, u, v, ri, rj):
    """absv * cos (phi), absv * sin (phi), with ri and rj reals."""
    e = f32(f32(f32(f32(a1 * ri) * ri) + f32(f32(a2 * ri) * rj)) + f32(f32(a3 * rj) * rj))
    absv = f32(float(norm) * math.exp(float(e)))
    phi = f32(f32(u * ri) + f32(v * rj))
    return f32(float(absv) * math.cos(float(phi))), f32(float(absv) * math.sin(float(phi)))


def _amplitude_edges(f, nxfft, nyfft):
    """The first row, then the first column of rows 1 .. nyfft-1 (sic), to
    their amplitudes."""
    for i in range(0, 2 * nxfft, 2):
        f[i] = _amp(f[i], f[i + 1])
        f[i + 1] = 0
    index = 0
    for _j in range(2, nyfft + 1):
        f[index] = _amp(f[index], f[index + 1])
        f[index + 1] = 0
        index += 2 * nxfft


def preplace(f, div, nxfft, nyfft, threshold, norm, model=False):
    """rg_preplace (rg_pgmodel with model): the frequencies where the
    divisor is below the threshold (all of them, model) replaced by the
    fitted Gaussian."""
    xcen = nxfft // 2 + 1
    ycen = nyfft // 2 + 1
    divpeak = f32(f32(threshold) * div[nxfft + 2 * (ycen - 1) * nxfft])
    a1, a2, a3, u, v = pgaussfit(f, div, nxfft, nyfft, divpeak, norm)
    index = 0
    for j in range(1, nyfft + 1):
        rj = j - ycen
        for i in range(1, nxfft + 1):
            ri = i - xcen
            k = index + 2 * i - 2
            if model or _amp(div[k], div[k + 1]) < divpeak:
                f[k], f[k + 1] = _model_value(norm, a1, a2, a3, u, v, f32(ri), f32(rj))
        index += 2 * nxfft
    _amplitude_edges(f, nxfft, nyfft)


def pnormfilt(f, norm):
    """rg_pnormfilt: amplitudes above the flux ratio cut down to it."""
    norm = f32(norm)
    for k in range(0, f.size, 2):
        val = _amp(f[k], f[k + 1])
        if val > norm:
            f[k] = f32(f32(f[k] / val) * norm)
            f[k + 1] = f32(f32(f[k + 1] / val) * norm)


def pfilter(pm: PM) -> None:
    """rg_pfilter: the kernel from the filtered ratio of the transforms.
    Amplitudes may overflow a real when squared, as in IRAF."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        _pfilter(pm)


def _pfilter(pm: PM) -> None:
    nx, ny = pm.nxfft, pm.nyfft
    conv = pm.fft.copy()
    if pm.filter == "cosbell":
        pcosbell(conv, nx, ny, _lo(pm.sx1), _lo(pm.sx2), _lo(pm.sy1), _lo(pm.sy2),
                 pm.radsym)
    elif pm.filter in ("replace", "model"):
        preplace(conv, pm.imfft, nx, ny, pm.threshold, pm.ratio,
                 model=pm.filter == "model")
    pnormfilt(conv, pm.ratio)
    _fshift(conv, nx, ny)
    X._fourn(conv, nx, ny, 2, -1)
    _fshift(conv, nx, ny)
    conv = (conv / f32(nx * ny)).astype(f32)
    ix = 1 + nx - 2 * (pm.knx // 2)
    iy = 1 + ny // 2 - pm.kny // 2
    out = np.empty((pm.kny, pm.knx), dtype=f32)
    for j in range(pm.kny):
        start = ix - 1 + 2 * nx * (iy - 1 + j)
        out[j] = conv[start:start + 2 * pm.knx:2]
    if pm.normfactor is not None:
        nf = f32(f32(pm.normfactor) / X._asum(out))
        out = (out * nf).astype(f32)
    pm.conv = out


# ------------------------------------------------------------ the kernel

def _sizes(ncols, nlines):
    nxfft = X.szfft(ncols, 0)
    nyfft = 1 if nlines == 1 else X.szfft(nlines, 0)
    return nxfft, nyfft


def _object_sum(pm: PM, data, ndim, nrp_cols, nrp_lines):
    """The background-subtracted, apodized, flux-weighted sum of the data
    regions of one image (rg_pfget's loop, one side)."""
    nscale = None
    wtsum = f32(0)
    total = None
    for (c1, c2, l1, l2) in pm.regions:
        buf = np.array(data[l1 - 1:l2, c1 - 1:c2], dtype=f32)
        nl, nc = buf.shape
        border = _border(buf, nrp_cols, nrp_lines)
        coeff = pscale(pm, border, nc, nl, nrp_cols, nrp_lines)
        X._subtract(buf, coeff[0], coeff[1], coeff[2])
        if pm.apodize > 0:
            X._apodize(buf, f32(pm.apodize))
        scale = _pnsum(buf, nrp_cols, nrp_lines)
        if scale is not None and nscale is None:
            nscale = f32(f32(1) / scale)
        scale = f32(1) if scale is None else f32(scale / nscale)
        buf = (buf * scale).astype(f32)
        wtsum = f32(wtsum + scale)
        total = buf if total is None else (total + buf).astype(f32)
    return total, wtsum


def pfget(pm: PM, ref, img, ndim, newref: bool) -> bool:
    """rg_pfget: the ratio of the transforms from the objects."""
    from .scombine import fp_equalr
    if not pm.regions:
        return False
    pcols = pm.pnx
    plines = 1 if ndim == 1 else pm.pny
    if newref:
        rsum, rwt = _object_sum(pm, ref, ndim, pcols, plines)
    isum, iwt = _object_sum(pm, img, ndim, pcols, plines)
    if iwt <= 0:
        return False
    if newref and not fp_equalr(rwt, 0.0):
        rsum = (rsum / rwt).astype(f32)
    if not fp_equalr(iwt, 0.0):
        isum = (isum / iwt).astype(f32)
    nlines, ncols = isum.shape
    nx, ny = _sizes(ncols, nlines)
    pm.nxfft, pm.nyfft = nx, ny
    pm.imfft = np.zeros(2 * nx * ny, dtype=f32)
    pm.fft = np.zeros(2 * nx * ny, dtype=f32)
    if newref:
        pm.reffft = np.zeros(2 * nx * ny, dtype=f32)
        _load(pm.fft, rsum, nx, 0)
        _load(pm.fft, isum, nx, 1)
        _forward(pm.fft, nx, ny)
        if pm.fluxratio is None:
            pm.ratio = (pg2norm(pm.fft, 2 * nx, ny) if pm.background == "none"
                        else pg20f(pm.fft, 2 * nx, ny))
        else:
            pm.ratio = f32(pm.fluxratio)
        pdivfft(pm.fft, pm.reffft, pm.imfft, 2 * nx, ny)
    else:
        _load(pm.imfft, isum, nx, 0)
        _forward(pm.imfft, nx, ny)
        if pm.fluxratio is None:
            with np.errstate(divide="ignore", invalid="ignore"):
                if pm.background == "none":
                    pm.ratio = f32(pg1norm(pm.reffft, 2 * nx, ny)
                                   / pg1norm(pm.imfft, 2 * nx, ny))
                else:
                    pm.ratio = f32(pg10f(pm.reffft, 2 * nx, ny)
                                   / pg10f(pm.imfft, 2 * nx, ny))
        else:
            pm.ratio = f32(pm.fluxratio)
        adivx(pm.reffft, pm.imfft, pm.fft, nx * ny)
    pnorm(pm.fft, nx, ny, pm.ratio)
    return True


def psfget(pm: PM, refpsf, inpsf, newref: bool) -> bool:
    """rg_psfget: the ratio of the transforms of the two psfs."""
    nlines, ncols = inpsf.shape
    nx, ny = _sizes(ncols, nlines)
    pm.nxfft, pm.nyfft = nx, ny
    pm.imfft = np.zeros(2 * nx * ny, dtype=f32)
    pm.fft = np.zeros(2 * nx * ny, dtype=f32)
    if newref:
        pm.reffft = np.zeros(2 * nx * ny, dtype=f32)
        _load(pm.fft, np.asarray(refpsf, dtype=f32), nx, 0)
        _load(pm.fft, np.asarray(inpsf, dtype=f32), nx, 1)
        _forward(pm.fft, nx, ny)
        pm.ratio = (pg2norm(pm.fft, 2 * nx, ny) if pm.fluxratio is None
                    else f32(pm.fluxratio))
        pdivfft(pm.fft, pm.reffft, pm.imfft, 2 * nx, ny)
    else:
        _load(pm.imfft, np.asarray(inpsf, dtype=f32), nx, 0)
        _forward(pm.imfft, nx, ny)
        if pm.fluxratio is None:
            with np.errstate(divide="ignore", invalid="ignore"):
                pm.ratio = f32(pg1norm(pm.reffft, 2 * nx, ny)
                               / pg1norm(pm.imfft, 2 * nx, ny))
        else:
            pm.ratio = f32(pm.fluxratio)
        adivx(pm.reffft, pm.imfft, pm.fft, nx * ny)
    pnorm(pm.fft, nx, ny, pm.ratio)
    return True


def psfm(pm: PM, ref, img, ndim, newref: bool, refpsf=None, inpsf=None,
         kernel=None) -> bool:
    """rg_psfm: compute (image, psf) or read (kernel) the kernel."""
    if pm.convolution == "kernel":
        k = np.asarray(kernel, dtype=f32)
        if k.ndim == 1:
            k = k.reshape(1, -1)
        pm.knx = k.shape[1]
        pm.kny = 1 if ndim == 1 else k.shape[0]
        pm.conv = np.ascontiguousarray(k[:pm.kny])
        return True
    if pm.convolution == "image":
        pm.knx = pm.pnx
        pm.kny = 1 if ndim == 1 else pm.pny
        ok = pfget(pm, ref, img, ndim, newref)
    else:
        p = np.asarray(inpsf)
        pm.knx = p.shape[-1]
        pm.kny = 1 if ndim == 1 else p.shape[0]
        ok = psfget(pm, refpsf, inpsf, newref)
    if not ok:
        pm.free()
        return False
    pfilter(pm)
    return True


# ------------------------------------------------------------ convolution

@jit
def _convolve(ext, nk, ncols, nlines, my, mx, out):
    nyk, nxk = nk.shape
    for line in range(nlines):
        for x in range(ncols):
            s = np.float32(0.0)
            for i in range(nyk):
                row = line + my - nyk // 2 + i
                for j in range(nxk):
                    s = s + nk[i, j] * ext[row, x + mx - nxk // 2 + j]
            out[line, x] = s


def pconvolve(data, kernel, boundary: str, constant: float):
    """rg_pconvolve: the input convolved with the kernel, IRAF's boundary
    extension outside it; acnvr's running sum, kernel line by line."""
    from .imshift import _extended
    d = np.asarray(data, dtype=f32)
    one = d.ndim == 1
    d2 = d.reshape(1, -1) if one else d
    nyk, nxk = kernel.shape
    m = max(nxk // 2 + 1, nyk // 2 + 1)
    if one:
        ext = _extended(d2[0], m, boundary, constant).reshape(1, -1)
        my = 0
    else:
        ext = _extended(d2, m, boundary, constant)
        my = m
    ext = np.ascontiguousarray(ext, dtype=f32)
    nk = np.ascontiguousarray(kernel[::-1, ::-1], dtype=f32)
    out = np.zeros(d2.shape, dtype=f32)
    _convolve(ext, nk, d2.shape[1], d2.shape[0], my, m, out)
    return out.reshape(d.shape)


def kernel_name(image: str) -> str:
    """rg_ptmpimage with prefix ker: ker + the image's root name."""
    import os
    root = image.split("[", 1)[0]
    return "ker" + os.path.basename(root)
