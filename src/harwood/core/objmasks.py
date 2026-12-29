"""Objects found above (or below) the sky, and the mask that covers them: what objmasks does.

From IRAF 2.18's noao/nproto/ace (skyfit.x, skyblock.x, convolve.x, detect.x, grow.x, mim.x and
mapio.x), in the order and the precision of its arithmetic:

1. a plane for the sky and a constant for its sigma, fitted to block averages of a few lines
   with the objects clipped (`fit_sky`);
2. the mean sky and the sigma in blocks, from histograms around that plane (`Blocks`);
3. the image convolved and compared with the sky; what stands out and touches is an object
   (`detect`), numbered from 11;
4. rings of pixels added around each (`grow`).

Where IRAF does not do what its manual says, the right thing is done here, each in a function
of its own that the tests replace to get IRAF's numbers: `_weights`, `_noise`, `_fraction`,
`_joins`, `_rivals`.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in Astronomy
Inc.; the notice is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import advice, iraffmt
from .jit import jit

f32 = np.float32
FIRST = 11                      #: the first object's number (NUMSTART)
BOUNDARY, DARK = 1 << 24, 1 << 26
SAMPLE = 5                      #: the maps are evaluated on one line of five

SKYMIN, FRACTION = 10000, f32(0.66)     # sky pixels a subblock needs
SIGBIN, HISTSTEP, MINPIX, MINBINS = 2.5, 0.01, 50, 500
FITLINES, NITER = 10, 5


def _nint(x: float) -> int:
    return int(math.floor(x + 0.5)) if x >= 0 else -int(math.floor(0.5 - x))


@dataclass
class Settings:
    """objmasks' parameters, and those of its hidden objmasks1 that change the mask."""

    blkstep: int = 1
    blksize: int = -10
    blknsubblks: int = 2
    skytype: str = "block"
    fitstep: float = 100
    fitblk1d: int = 10
    fithclip: float = 2.0
    fitlclip: float = 3.0
    fitxorder: int = 2
    fityorder: int = 2
    convolve: str = "block 3 3"
    hsigma: float = 3.0
    lsigma: float = 10.0
    hdetect: bool = True
    ldetect: bool = False
    neighbors: int = 8
    minpix: int = 6
    sigavg: float = 4.0
    sigmax: float = 4.0
    bpval: int | None = None
    ngrow: int = 2
    agrow: float = 2.0
    updatesky: bool = True


# ------------------------------------------------------------------ maps

def _fraction(line: int, line1: int, line2: int) -> float:
    """How far a line is between two sampled ones. IRAF divides by five also at the end of
    the image, where they are closer."""
    return (line - line1) / (line2 - line1)


def sampled(row, nl: int, nc: int, every: int = SAMPLE) -> np.ndarray:
    """map_glr: a map evaluated by `row` on one line of five, and linear between them."""
    out = np.empty((nl, nc), f32)
    if every == 1:
        for line in range(1, nl + 1):
            out[line - 1] = row(line)
        return out
    for line1 in range(1, nl + 1, every):
        line2 = min(nl, line1 + every)
        out[line1 - 1] = first = row(line1)
        if line2 == line1:
            break
        out[line2 - 1] = last = row(line2)
        for line in range(line1 + 1, line2):
            b = f32(_fraction(line, line1, line2))
            out[line - 1] = f32(f32(1) - b) * first + b * last
    return out


def surface_map(surface, shape) -> np.ndarray:
    from . import gsurfit

    nl, nc = shape
    x = np.arange(1, nc + 1, dtype=f32)
    return sampled(lambda line: gsurfit.vector(surface, x, np.full(nc, line, f32)), nl, nc)


def block_map(blocks: np.ndarray, scale, shift, shape, every: int = SAMPLE) -> np.ndarray:
    """mim_glr: a small image seen at the size of the big one, by a bicubic spline (bilinear
    under four blocks). Pixel p of the image is at scale * p + shift in the map, (x, y). The
    maps of the sky are read on one line of five, and those of exposure on every line."""
    from . import msi

    nl, nc = shape
    height, width = blocks.shape
    (sx, sy), (ox, oy) = ([_nint(1e6 * v) / 1e6 for v in pair] for pair in (scale, shift))
    if all(abs(v - round(v)) <= 1e-3 for v in (sx, sy, ox, oy)):
        ix = np.clip(np.rint(sx * np.arange(1, nc + 1) + ox).astype(int), 1, width) - 1
        iy = np.clip(np.rint(sy * np.arange(1, nl + 1) + oy).astype(int), 1, height) - 1
        return sampled(lambda line: np.asarray(blocks[iy[line - 1], ix], f32), nl, nc,
                       every)
    low = min(height, width)
    fitted = msi.msifit("spline3" if low > 3 else "linear" if low > 1 else "nearest", blocks)
    x = np.arange(1, nc + 1, dtype=f32) * f32(sx) + f32(ox)
    x = np.maximum(f32(1), np.minimum(f32(width), x))

    def row(line):
        y = f32(f32(f32(sy) * f32(line)) + f32(oy))
        return msi.msivector(fitted, x, np.full(nc, max(f32(1), min(f32(height), y)), f32))

    return sampled(row, nl, nc, every)


# ------------------------------------------------------------ the first sky

@jit
def _blkavg(values, w, size, out, wout):
    """blkavg: weighted means of blocks of `size`, the last one with what is left. Blocks
    without a good pixel are left out."""
    n = values.size
    zero = np.float32(0)
    i, count, length = 0, 0, size
    while i < n:
        if i + 1 > n - 2 * size + 1:
            length = n - i
        total, wsum = zero, zero
        for _ in range(length):
            total = total + w[i] * values[i]
            wsum = wsum + w[i]
            i += 1
        if wsum > zero:
            out[count] = total / wsum
            wout[count] = wsum
            count += 1
    return count


def _averaged(values, w, size):
    if size == 1:
        return np.array(values, f32), np.array(w, f32)
    out, wout = np.empty(values.size, f32), np.empty(values.size, f32)
    n = _blkavg(np.ascontiguousarray(values, f32), w, size, out, wout)
    return out[:n], wout[:n]


def _root_exposure(exposure) -> np.ndarray:
    """expsigma's factor: the square root of the exposure, 1 where there is none."""
    return np.where(exposure == 0, f32(1), np.sqrt(np.maximum(exposure, 0)))


def _lines(nl: int, step: float, yorder: int):
    """The lines the plane is fitted to: the first, the last and the step. An image too short
    for the margin of half a step, which IRAF stops on, is used from end to end."""
    l1, l2 = int(1 + step / 2), int(nl - step / 2)
    if l2 <= l1:
        l1, l2 = 1, nl
    pieces = max(_nint((l2 - l1) / step), yorder + 2, FITLINES)
    return l1, l2, f32(f32(l2 - l1) / f32(pieces))


def fit_sky(data, bad, exposure, sky, sigma, s: Settings, said: list):
    """sky_fit: (sky, sigma) as surfaces, each only where the one given is None."""
    from . import curfit, gsurfit
    from .examine import _amedr

    nl, nc = data.shape
    dosky, dosig = sky is None, sigma is None
    l1, l2, step = _lines(nl, s.fitstep, s.fitxorder)
    what = "sky and sigma by surface fits" if dosky and dosig \
        else "sky by surface fit" if dosky else "sigma by surface fit"
    said += [f"    Determine {what}:",
             f"      start line = {l1}, end line = {l2}, step = {step:.1f}",
             f"      xorder = {s.fitxorder}, yorder = {s.fityorder}, xterms = half",
             f"      hclip = {iraffmt.g(s.fithclip)}, lclip = {iraffmt.g(s.fitlclip)}"]
    x1 = np.arange(1, nc + 1, dtype=f32)
    size, root = s.fitblk1d, f32(np.sqrt(f32(s.fitblk1d)))
    hclip, lclip = f32(s.fithclip), f32(s.fitlclip)

    def surface(xorder, yorder):
        return gsurfit.init("chebyshev", xorder, yorder, gsurfit.XHALF, 1.0, float(nc), 1.0,
                            float(nl), real=True)

    def line_fit(order, y, w):
        curve = curfit.Curve("chebyshev", order, x1[0], x1[-1])
        curve.accumulate(x, y, w)
        if curve.solve() == curfit.NO_DEG_FREEDOM:
            _too_few()
        return curve.vector_at(x)

    skyfit = surface(s.fitxorder, s.fityorder) if dosky else None
    sigfit = surface(1, 1) if dosig else None
    for j in range(nl + 1):
        line = _nint(f32(l1) + f32(j) * step)
        if line > l2 or (j and step == 0):
            break
        row = slice(line - 1, line)
        w1 = np.ones(nc, f32)
        if bad is not None and bad[row].any():
            w1[bad[row][0] != 0] = 0
            if np.count_nonzero(w1) < 10:
                continue
        x, w = _averaged(x1, w1, size)
        z, _ = _averaged(data[row][0], w1, size)
        if not dosky:
            skydata, _ = _averaged(sky[row][0], w1, size)
        if exposure is not None:
            rootexp = _root_exposure(_averaged(exposure[row][0], w1, size)[0])
        if not dosig:
            sigdata, _ = _averaged(sigma[row][0], w1, size)
            sigdata = sigdata / root
            if exposure is not None:
                sigdata = sigdata / rootexp
        for i in range(NITER):
            if dosky:
                skydata = line_fit(s.fitxorder, z, w)
            r = z - skydata
            if dosig:
                a = np.abs(r) / f32(0.7979)
                if exposure is not None:
                    a = a * rootexp
                sigdata = np.full(x.size, _amedr(a), f32) if i == 0 else line_fit(1, a, w)
                if exposure is not None:
                    sigdata = sigdata / rootexp
            out = (w != 0) & ((r > hclip * sigdata) | (r < -lclip * sigdata))
            if not out.any():
                break
            w[out] = 0
        y = np.full(x.size, line, f32)
        if dosky:
            gsurfit.accumulate(skyfit, x, y, z, w)
        if dosig:
            gsurfit.accumulate(sigfit, x, y, a * root, w)
    for fitted in (skyfit, sigfit):
        if fitted is not None and gsurfit.solve(fitted) == gsurfit.NO_DEG_FREEDOM:
            _too_few()
    return (surface_map(skyfit, data.shape) if dosky else sky,
            surface_map(sigfit, data.shape) if dosig else sigma)


def _too_few():
    advice.fail("too few pixels to fit the sky to (IRAF's 'Fitting error')",
                "check the bad pixel mask, or give the sky and its sigma with --skys and "
                "--sigmas")


# --------------------------------------------------------- the sky in blocks

@jit
def _histograms(data, sky, sig, exposure, bad, step, ncs, nls, nx, ny, nbins, a, b,
                bins, skys, sigs, exps, count):
    """skb_accum: each good pixel within the histogram's limits, in its subblock."""
    hasexp, hasbad = exposure.size > 0, bad.size > 0
    for y in range(0, nls * ny, step):
        j = y // ny
        for x in range(ncs * nx):
            if hasbad and bad[y, x] != 0:
                continue
            s, t = sky[y, x], sig[y, x]
            at = a * (data[y, x] - s) / t + b
            if not (at >= 1 and at < nbins + 1):
                continue
            i = x // nx
            bins[j, i, int(at) - 1] += 1
            skys[j, i] += s
            sigs[j, i] += t
            if hasexp:
                exps[j, i] += exposure[y, x]
            count[j, i] += 1


@jit
def _evaluate(bins, sky, sig, root, n, nav, a, b, sigfac):
    """skb_blkeval of one histogram: the sky at 3 median - 2 mean of the squared, smoothed
    histogram, and the sigma from the mean absolute deviation about it."""
    nbins = bins.size
    m = nav // 2
    smooth = np.zeros(nbins, np.int64)
    for j in range(nbins):
        for k in range(max(0, j - m), min(nbins - 1, j + m) + 1):
            smooth[k] += bins[j]
    sum1 = sum2 = sum3 = x = wt = 0.0
    for j in range(nbins):
        wt = np.float64(np.float32(smooth[j]) / np.float32(n))
        wt = wt * wt
        sum1 += wt * (j + 1)
        sum2 += wt
    at = nbins + 1
    for j in range(nbins):
        wt = np.float64(np.float32(smooth[j]) / np.float32(n))
        wt = wt * wt
        sum3 = sum3 + wt + x
        if sum3 >= sum2:
            at = j + 1
            break
        x = wt
    mean = sum1 / sum2
    median = at - (sum3 - sum2) / (wt + x)
    middle = mean - 3 * (mean - median)
    out = ((middle + 0.5 - b) / a) * sig + sky
    sum1 = sum2 = 0.0
    for j in range(nbins):
        sum1 += smooth[j] * abs(j + 1 - middle)
        sum2 += smooth[j]
    return out, sum1 / sum2 / a * sig * root * sigfac


def _sigfac() -> np.float32:
    """From the mean absolute deviation to sigma, in a normal curve cut where the histogram
    is."""
    sum1 = sum2 = 0.0
    x = -SIGBIN
    while x <= SIGBIN:
        y = math.exp(-x * x / 2.0)
        sum1 += abs(x) * y
        sum2 += y
        x += float(f32(0.01))
    return f32(sum2 / sum1)


@dataclass
class Blocks:
    """skb_iminit: the image in blocks, each of nsub x nsub subblocks."""

    shape: tuple[int, int]
    blksize: int
    nsub: int
    step: int = 1
    nx: int = field(init=False)         # pixels of a subblock
    ny: int = field(init=False)

    def __post_init__(self):
        nl, nc = self.shape
        if self.blksize < 0:
            self.nx = self.ny = max(MINPIX, min(nc, nl) // (self.nsub * -self.blksize))
        else:
            self.nx = max(MINPIX, min(nc, self.blksize) // self.nsub)
            self.ny = max(MINPIX, min(nl, self.blksize) // self.nsub)
        # A frame narrower than a subblock is one subblock.
        self.nx, self.ny = min(self.nx, nc), min(self.ny, nl)
        self.ncs, self.nls = nc // self.nx, nl // self.ny
        self.nbx = (self.ncs + self.nsub - 1) // self.nsub
        self.nby = (self.nls + self.nsub - 1) // self.nsub
        pixels = self.nx * self.ny
        self.least = min(SKYMIN, _nint(float(f32(FRACTION * f32(self.nx)) * f32(self.ny))))
        nbins = _nint(2 * SIGBIN / HISTSTEP)
        self.nbins = nbins + (nbins + 1) % 2
        nav = _nint(self.nbins / max(1, min(self.nbins, pixels // MINBINS)))
        self.nav = nav + (nav + 1) % 2
        if self.step > 1:
            self.step = min(1 + self.ny // 30, self.step)
            self.least //= self.step

    @property
    def scale(self):
        """Where a pixel of the image falls in the map: (x, y) scale and shift."""
        return (float(f32(1.0 / (self.nx * self.nsub))),
                float(f32(1.0 / (self.ny * self.nsub)))), (0.5, 0.5)

    def said(self) -> list[str]:
        out = [f"      Number of blocks: {self.nbx} {self.nby}",
               "      Number of pixels per block: "
               f"{self.nx * self.nsub} {self.ny * self.nsub}",
               f"      Number of subblocks: {self.ncs} {self.nls}",
               f"      Number of pixels per subblock: {self.nx} {self.ny}"]
        return out + ([f"      Line sampling step: {self.step}"] if self.step > 1 else [])

    def measure(self, data, sky, sigma, exposure, bad):
        """(sky, sigma) in the blocks; None when no block has sky enough."""
        none3 = np.empty((0, 0), f32)
        shape = (self.nls, self.ncs)
        bins = np.zeros((*shape, self.nbins), np.int64)
        skys, sigs, exps = (np.zeros(shape, f32) for _ in range(3))
        count = np.zeros(shape, np.int64)
        a, b = f32(1.0 / HISTSTEP), f32(self.nbins / 2.0 + 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            _histograms(data, sky, sigma, none3 if exposure is None else exposure,
                        np.empty((0, 0), np.int32) if bad is None else bad, self.step,
                        self.ncs, self.nls, self.nx, self.ny, self.nbins, a, b, bins, skys,
                        sigs, exps, count)
        factor = float(_sigfac())
        for j, i in np.ndindex(shape):
            n = int(count[j, i])
            if n < max(1, self.least):
                skys[j, i] = sigs[j, i] = np.nan
                continue
            root = 1.0 if exposure is None else math.sqrt(float(exps[j, i] / f32(n)))
            skys[j, i], sigs[j, i] = _evaluate(
                bins[j, i], float(skys[j, i] / f32(n)), float(sigs[j, i] / f32(n)), root, n,
                self.nav, float(a), float(b), factor)
        out = [self._merge(_grown(v)) for v in (skys, sigs)]
        return None if any(v is None for v in out) else tuple(out)

    def _merge(self, sub):
        """skb_merge: the mean of a block's subblocks without the lowest and the highest."""
        out = np.empty((self.nby, self.nbx), f32)
        for j, i in np.ndindex(out.shape):
            n = self.nsub
            part = sub[j * n:(j + 1) * n, i * n:(i + 1) * n].ravel()
            part = part[~np.isnan(part)]
            total = f32(0)
            for value in part:
                total = f32(total + value)
            if part.size > 2:
                total = f32(f32(f32(total - part.min()) - part.max()) / f32(part.size - 2))
            elif part.size >= min(_nint(self.ncs / self.nbx), _nint(self.nls / self.nby)):
                total = f32(total / f32(part.size))
            else:
                total = f32(np.nan)
            out[j, i] = total
        if np.isnan(out).all():
            return None
        return _interp2(out) if np.isnan(out).any() else out


def _grown(sub):
    """skb_grow: a subblock without sky enough takes its eight neighbours with it."""
    if sub.shape[0] == 1:
        return sub
    out = sub.copy()
    for j, i in np.argwhere(np.isnan(sub)):
        out[max(0, j - 1):j + 2, max(0, i - 1):i + 2] = np.nan
    return out


def _interp1(values):
    """interp1: linear between the good values, the nearest one beyond them. None if none."""
    good = np.flatnonzero(~np.isnan(values))
    if good.size == 0:
        return None
    out = values.copy()
    out[:good[0]] = values[good[0]]
    out[good[-1] + 1:] = values[good[-1]]
    for i1, i in zip(good[:-1], good[1:], strict=True):
        v = values[i]
        dv = f32(f32(v - values[i1]) / f32(i - i1))
        for j in range(i1 + 1, i):
            out[j] = f32(v + f32(dv * f32(j - i)))
    return out


def _interp2(values):
    """interp2: the mean of the interpolations along the lines and along the columns."""
    nl, nc = values.shape
    along = [_interp1(row) for row in values]
    good = [i for i, row in enumerate(along) if row is not None]
    out = np.empty_like(values)
    for i in good:
        out[i] = along[i]
    for j in range(nc):
        down = _interp1(values[:, j])
        for i in range(nl):
            if down is not None:
                out[i, j] = f32(f32(out[i, j] + down[i]) / f32(2)) if i in good else down[i]
            elif i not in good:
                # The nearest line with sky; as far one way as the other, the one above.
                out[i, j] = out[min(good, key=lambda k: (abs(k - i), -k)), j]
    return out


# ----------------------------------------------------------- the convolution

def kernel(text: str) -> np.ndarray:
    """cnvparse: '', 'block 3 3', 'bilinear 5 3', 'gauss 7 7 1.5 1.5', '@file' or the weights,
    '1 2 1, 2 3 2, 1 2 1'."""
    text = text.strip()
    how = "write it as 'block 3 3', 'bilinear 5 5', 'gauss 7 7 1.5 1.5', '1 2 1, 2 3 2, " \
          "1 2 1' or @file"
    if not text:
        return np.ones((1, 1), f32)
    if text[0].isalpha():
        name, *rest = text.replace(",", " ").split()
        try:
            nx, ny = int(rest[0]), int(rest[1])
            sx, sy = (float(rest[2]), float(rest[3])) if name == "gauss" else (1.0, 1.0)
        except (IndexError, ValueError):
            name = ""
        if name not in ("block", "bilinear", "gauss") or min(nx, ny) < 1 or sx * sy <= 0:
            advice.fail(f"Unrecognized convolution: '{text}'", how)
        i, j = np.arange(nx) - nx // 2, (np.arange(ny) - ny // 2)[:, None]
        if name == "block":
            out = np.ones((ny, nx), f32)
        elif name == "bilinear":
            out = ((nx // 2 - abs(i) + 1) * (ny // 2 - abs(j) + 1)).astype(f32)
        else:
            out = np.exp(-(i ** 2 / (2 * sx * sx) + j ** 2 / (2 * sy * sy))).astype(f32)
    else:
        if text[0] == "@":
            try:
                lines = Path(text[1:].strip()).read_text(encoding="utf-8").splitlines()
            except OSError as error:
                advice.fail(f"Cannot open file ({text[1:]}): {error.strerror}", how)
            lines = [line for line in lines if line.strip()]
        else:
            lines = text.split(",")
        try:
            rows = [[float(v) for v in line.split()] for line in lines]
        except ValueError:
            advice.fail(f"Unrecognized convolution: '{text}'", how)
        if not rows or not rows[0] or len({len(row) for row in rows}) != 1:
            advice.fail("Number of convolution elements inconsistent",
                        "give as many weights in each line")
        out = np.array(rows, f32)
    if out.shape[0] % 2 != 1 or out.shape[1] % 2 != 1:
        advice.fail("Convolution size must be odd", "use 3, 5, 7...")
    if not out.sum() > 0:
        advice.fail("the weights of the convolution add up to nothing", how)
    return out


def _weights(k: np.ndarray):
    """The kernel with its sum taken to one, and by how much it lowers the noise.

    convolve.x takes each line that is a multiple of the first for the first itself before it
    adds the weights up, so that a bilinear or a gauss does not add up to one and the whole
    image is above the sky; and it takes the square root of the sum for the noise, which is
    right only when every weight is 1."""
    total = f32(0)
    for row in k:
        part = f32(0)
        for value in row:
            part = f32(part + value)
        total = f32(total + part)
    k = (k / total).astype(f32)
    return k, f32(1.0 / math.sqrt(float((k.astype(float) ** 2).sum())))


def _noise(k: np.ndarray, whole: np.float32) -> bool:
    """Whether the noise is that of the good pixels under the kernel, as the manual says:
    IRAF keeps the whole kernel's next to a bad pixel."""
    return True


@jit
def _convolve(data, bad, k, out, noise, whole, local):
    ny, nx = k.shape
    nl, nc = data.shape
    hasbad = bad.size > 0
    y2, x2 = ny // 2, nx // 2
    zero = np.float32(0)
    sums = np.zeros(ny, np.float32)
    for j in range(ny):
        for i in range(nx):
            sums[j] = sums[j] + k[j, i]
    for y in range(nl):
        for x in range(nc):
            total, weight, squares, missing = zero, zero, 0.0, False
            for j in range(ny):
                yy = y + j - y2
                if yy < 0:
                    yy = -yy
                elif yy > nl - 1:
                    yy = 2 * (nl - 1) - yy
                val, wt = zero, sums[j]
                for i in range(nx):
                    xx = x + i - x2
                    if xx < 0:
                        xx = -xx
                    elif xx > nc - 1:
                        xx = 2 * (nc - 1) - xx
                    if hasbad and bad[yy, xx] != 0:
                        wt = wt - k[j, i]
                        missing = True
                    else:
                        val = val + data[yy, xx] * k[j, i]
                        squares += np.float64(k[j, i]) * np.float64(k[j, i])
                total = total + val
                weight = weight + wt
            if hasbad and weight != zero:
                total = total / weight
            out[y, x] = total
            if hasbad:
                noise[y, x] = whole
                if local and missing and squares > 0:
                    noise[y, x] = np.float32(np.float64(weight) / np.sqrt(squares))


def convolved(data, bad, text: str):
    """convolve: the image through the kernel, reflected at its edges, and what the sigma of
    the sky is divided by there."""
    k = kernel(text)
    if k.size == 1:
        return data, f32(1)
    if k.shape[0] // 2 >= data.shape[0] or k.shape[1] // 2 >= data.shape[1]:
        advice.fail("the convolution is larger than the image", "use a smaller --convolve")
    k, whole = _weights(k)
    out = np.empty_like(data)
    noise = np.empty_like(data) if bad is not None else np.empty((0, 0), f32)
    _convolve(data, np.empty((0, 0), np.int32) if bad is None else bad, k, out, noise, whole,
              _noise(k, whole))
    return out, (whole if bad is None else noise)


# ------------------------------------------------------------- the detection

def _joins() -> bool:
    """Whether two objects that touch only through the corners of a pixel below them are one.
    With eight neighbours they are, and dadd forgets it."""
    return True


@jit
def _root(parent, i):
    while parent[i] != i:
        i = parent[i]
    return i


@jit
def _label(state, value, eight, joins, labels, parent, dark, npix, flux, peak):
    """detect1 and dadd: objects numbered from 1 as they are met, line by line. Returns how
    many, or -1 when there is no room."""
    nl, nc = state.shape
    count = 0
    for y in range(nl):
        for x in range(nc):
            kind = state[y, x]
            if kind == 0:
                continue
            left = labels[y, x - 1] if x > 0 and state[y, x - 1] == kind else 0
            up = upleft = upright = 0
            if y > 0:
                if state[y - 1, x] == kind:
                    up = labels[y - 1, x]
                if eight and x > 0 and state[y - 1, x - 1] == kind:
                    upleft = labels[y - 1, x - 1]
                if eight and x < nc - 1 and state[y - 1, x + 1] == kind:
                    upright = labels[y - 1, x + 1]
            other = 0
            if left:
                num = left
                other = upright if eight else up
            elif upleft:
                num = _root(parent, upleft)
                if joins:
                    other = upright
            elif up:
                num = _root(parent, up)
            elif upright:
                num = _root(parent, upright)
            else:
                count += 1
                if count >= parent.size:
                    return -1
                num = count
                parent[num] = num
                dark[num] = kind == 2
            if other:
                other = _root(parent, other)
                if other != num:
                    npix[num] += npix[other]
                    flux[num] = flux[num] + flux[other]
                    peak[num] = max(peak[num], peak[other])
                    npix[other] = 0
                    parent[other] = num
            labels[y, x] = num
            npix[num] += 1
            flux[num] = flux[num] + value[y, x]
            peak[num] = max(peak[num], value[y, x])
    return count


@dataclass
class Objects:
    labels: np.ndarray          #: 0, or the object's number from 1
    npix: np.ndarray            #: by number; [0] is not used
    flux: np.ndarray
    dark: np.ndarray

    def __len__(self) -> int:
        return self.npix.size - 1


def detect(data, sky, sigma, bad, s: Settings) -> Objects:
    """The pixels above (below) the sky by hsigma (lsigma), joined where they touch. The ones
    of fewer than minpix pixels, or neither bright enough at the peak nor on the whole, are
    dropped."""
    smooth, weight = convolved(data, bad, s.convolve)
    excess, noise = smooth - sky, sigma / weight
    state = np.zeros(data.shape, np.int8)
    if s.hdetect:
        state[excess > f32(s.hsigma) * noise] = 1
    if s.ldetect:
        state[excess < -f32(s.lsigma) * noise] = 2
    if bad is not None:
        state[bad != 0] = 0
    del smooth, excess, noise
    with np.errstate(divide="ignore", invalid="ignore"):
        value = (data - sky) / sigma
        if s.ldetect:
            value = np.where(state == 2, (f32(2) * sky - data - sky) / sigma, value)
    room = data.size // 100 + 1000
    while True:
        labels = np.zeros(data.shape, np.int32)
        parent, npix = np.zeros(room, np.int32), np.zeros(room, np.int64)
        flux, peak = np.zeros(room, f32), np.zeros(room, f32)
        dark = np.zeros(room, np.bool_)
        count = _label(state, value, s.neighbors == 8, _joins(), labels, parent, dark, npix,
                       flux, peak)
        if count >= 0:
            break
        room *= 4
    # drenum
    npix, flux, peak = npix[:count + 1], flux[:count + 1], peak[:count + 1]
    mean = flux / np.sqrt(np.maximum(npix, 1).astype(f32))
    keep = (npix >= max(1, s.minpix)) & (mean >= 0) \
        & ~((peak < f32(s.sigmax)) & (mean < f32(s.sigavg)))
    keep[0] = False
    number = np.where(keep, np.cumsum(keep), 0)
    final = np.array([number[_root(parent, i)] if i else 0 for i in range(count + 1)],
                     np.int32)
    first = np.zeros(1)
    return Objects(final[labels], np.concatenate([first, npix[keep]]).astype(np.int64),
                   np.concatenate([first, flux[keep]]).astype(f32),
                   np.concatenate([first, dark[:count + 1][keep]]).astype(bool))


# ----------------------------------------------------------------- the rings

def _rivals(flux: np.ndarray) -> np.ndarray:
    """A pixel between two objects goes to the brighter one, as the manual says; IRAF clears
    the fluxes just before, and gives it to the first it looks at."""
    return flux


@jit
def _ring(labels, blocked, npix, flux, grown, out):
    nl, nc = labels.shape
    added = 0
    for y in range(nl):
        for x in range(nc):
            out[y, x] = labels[y, x]
            if labels[y, x] != 0 or blocked[y, x]:
                continue
            best = 0
            for dy, dx in ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1),
                           (1, 1)):
                yy, xx = y + dy, x + dx
                if yy < 0 or xx < 0 or yy >= nl or xx >= nc:
                    continue
                num = labels[yy, xx]
                if num == 0 or num == best or grown[num]:
                    continue
                if best == 0 or flux[best] < flux[num]:
                    best = num
            if best:
                out[y, x] = best
                npix[best] += 1
                added += 1
    return added


def grow(found: Objects, blocked, ngrow: int, agrow: float) -> np.ndarray:
    """grow: up to ngrow rings around each object, until its area is agrow times what was
    detected."""
    labels, npix = found.labels, found.npix.copy()
    flux = np.asarray(_rivals(found.flux), f32)
    grown = np.zeros(npix.size, np.bool_)
    for _ in range(ngrow):
        out = np.empty_like(labels)
        added = _ring(labels, blocked, npix, flux, grown, out)
        labels = out
        grown |= npix.astype(f32) / np.maximum(found.npix, 1).astype(f32) >= f32(agrow)
        if grown[1:].all() or not added:
            break
    return labels


# -------------------------------------------------------------- the mask

def _boundary(mask: np.ndarray) -> np.ndarray:
    """bndry: the pixels of an object that touch, by a side or a corner, what is not it."""
    padded = np.pad(mask, 1, constant_values=-1)
    inside = np.ones(mask.shape, bool)
    for dy in range(3):
        for dx in range(3):
            inside &= padded[dy:dy + mask.shape[0], dx:dx + mask.shape[1]] == mask
    return (mask >= FIRST) & ~inside


def encode(labels, dark, bad, omtype: str, bpval: int | None = None) -> np.ndarray:
    """omwrite: boolean, numbers, colors or all."""
    mask = np.where(labels > 0, labels + FIRST - 1, 0).astype(np.int32)
    if bad is not None:
        value = np.minimum(bad if bpval is None else bpval, FIRST - 1)
        mask = np.where((bad != 0) & (value > 0), value, mask).astype(np.int32)
    if omtype == "boolean":
        return np.minimum(mask, 1)
    if omtype == "colors":
        return np.where(mask >= FIRST, mask % 8 + 2, np.minimum(mask, 1)).astype(np.int32)
    if omtype == "all":
        flags = np.where(_boundary(mask), BOUNDARY, 0) + np.where(dark[labels], DARK, 0)
        return (mask + flags).astype(np.int32)
    return mask


# ------------------------------------------------------------------- the task

@dataclass
class Made:
    mask: np.ndarray
    objects: int
    sky: np.ndarray | None              #: what was measured, in blocks or whole
    sigma: np.ndarray | None
    blocks: Blocks | None               #: None when they are as large as the image
    said: list[str]
    notes: list


def _over(sigma, exposure):
    return sigma if exposure is None else sigma / _root_exposure(exposure)


def make(data, bad, s: Settings, omtype: str = "numbers", sky=None, sigma=None, exposure=None,
         names: tuple[str, str] = ("", ""), sources: tuple[str, str] = ("", ""),
         target: str = "") -> Made:
    """ace. `sky` and `sigma` as large as the image are used as they are; `names` are the maps
    to write, if any, and `sources` how the ones given are called."""
    said, notes = ["  Set sky and sigma:"], []
    data = np.ascontiguousarray(data, f32)
    if bad is not None:
        bad = np.ascontiguousarray(bad, np.int32)
    lost = ~np.isfinite(data)
    if lost.any():
        bad = np.where(lost, np.maximum(1, 0 if bad is None else bad), 0 if bad is None
                       else bad).astype(np.int32)
        data = np.where(lost, f32(0), data)
    given = (sky is not None, sigma is not None)
    for what, name in zip(("sky", "sigma"), sources, strict=True):
        if name:
            said.append(f"    Use {name}".replace("@", what, 1))
    blocks, small = None, None
    if not all(given):
        full = fit_sky(data, bad, exposure, sky, sigma, s, said)
        kind = "sky and sigma" if not any(given) else "sky" if not given[0] else "sigma"
        if s.skytype == "block":
            said.append(f"    Determine {kind} by block statistics:")
            blocks = Blocks(data.shape, s.blksize, s.blknsubblks, s.blkstep)
            said += blocks.said()
            small = blocks.measure(data, full[0], _over(full[1], exposure), exposure, bad)
            if small is None:
                advice.fail("no block of the image has enough sky: more than a third of every "
                            "one is objects or bad pixels",
                            "use larger blocks (--blksize -3), --skytype fit, or give the sky "
                            "and its sigma with --skys and --sigmas")
            full = [full[i] if given[i] else block_map(small[i], *blocks.scale, data.shape)
                    for i in range(2)]
            said += [f"    Write sky map: {names[i]}" for i in range(2)
                     if names[i] and not given[i]]
        sky, sigma = full
    if not (sigma[bad == 0] if bad is not None else sigma).min() > 0:
        advice.fail("the sigma of the sky is not positive everywhere",
                    "give it with --sigmas: a number, or a map")
    noise = _over(sigma, exposure)
    said.append("  Detect objects:")
    k = kernel(s.convolve)
    if k.size > 1:
        said.append("    Convolution:")
        said += ["     " + "".join(" " + iraffmt.printf(v, "g", 3).rjust(7) for v in row)
                 for row in k]
    found = detect(data, sky, noise, bad, s)
    said.append(f"    {len(found)} objects detected")
    wanted = [bool(names[i]) and not given[i] for i in range(2)]
    if s.updatesky and any(wanted):
        again = Blocks(data.shape, s.blksize, s.blknsubblks)
        better = again.measure(data, sky, noise, exposure, bad)
        if better is None:
            notes.append(advice.warn("too little sky is left to measure it again without the "
                                     "objects: the maps are the first ones",
                                     "use larger blocks, --blksize -3"))
        else:
            verb = "Update" if blocks is not None else "Write"
            blocks = again
            small = [better[i] if wanted[i] or small is None else small[i] for i in range(2)]
            said += [f"    {verb} sky map: {names[i]}" for i in range(2) if wanted[i]]
    labels = found.labels
    if not (s.ngrow < 1 and s.agrow <= 1):
        said.append(f"  Grow objects: ngrow = {s.ngrow}, agrow = {iraffmt.g(s.agrow)}")
        blocked = np.zeros(data.shape, np.bool_) if bad is None else (
            bad != 0 if s.bpval is None or s.bpval > 0 else np.zeros(data.shape, np.bool_))
        labels = grow(found, blocked, s.ngrow, s.agrow)
    if target:
        said.append(f"  Write object mask: {target}")
    maps = small if small is not None else (sky, sigma)
    return Made(encode(labels, found.dark, bad, omtype, s.bpval), len(found),
                maps[0] if wanted[0] else None, maps[1] if wanted[1] else None, blocks, said,
                notes)
