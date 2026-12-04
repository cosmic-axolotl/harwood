"""IRAF's linmatch (images.immatch), batch mode.

The linear transformation, reference = bscale * input + bzero, that matches
the intensities of an input image to a reference: from statistics of
regions of the two images (their means, medians or modes, or a least
squares fit of the pixels), from photometry files of objects in both, from
numbers, or read back from the database. Each region gives its own pair; the
pairs are averaged with weights 1 / error ** 2, optionally rejecting outliers,
and for the mean, median and mode a straight line is then fitted through the
regions' statistics.

Every operation is ported from the C that f2c makes of IRAF's SPP, the mix of
single and double precision included, and IRAF's quirks are kept where the
numbers depend on them: a bzero algorithm other than bscale's is ignored
unless bscale is a number (rg_lsets); rg_avstats is handed the bscale error
for the bzero error, which a single good region reports; the regions are cut
in the input with the shift truncated to an integer; the state of the regions
(the rejections included) carries from one image to the next.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import xregister as X

f32 = np.float32
INDEFR = f32(1.6e38)
INDEFI = -2147483647
MAX_REAL = f32(9.9e36)
SCALINGS = ("mean", "median", "mode", "fit", "photometry", "file")
NUMBER = "number"
LMODE_NMIN = 10
LMODE_ZRANGE = f32(1.0)
LMODE_ZBIN = f32(0.1)
LMODE_ZSTEP = f32(0.01)
NO, BADREGION, BADSIGMA = 0, 1, 2


class LinmatchError(ValueError):
    pass


def _isindef(v) -> bool:
    return v is None or f32(v) == INDEFR


def _dic(word: str, choices) -> str | None:
    """strdic: the choice the word names, unique abbreviations allowed."""
    w = word.strip().lower()
    if not w:
        return None
    if w in choices:
        return w
    hits = [c for c in choices if c.startswith(w)]
    return hits[0] if len(hits) == 1 else None


def _ctor(word: str):
    try:
        return f32(float(word))
    except ValueError:
        return None


def parse_scaling(text: str):
    """rg_glpars + rg_lsets (BSSTRING, BZSTRING): (bsalg, bzalg, cbscale,
    cbzero). A bzero algorithm is taken only when bscale is a number;
    otherwise bzero follows bscale's (sic)."""
    words = text.split()
    s1 = words[0] if words else ""
    bs = _dic(s1, SCALINGS)
    cbscale, cbzero = f32(1.0), f32(0.0)
    if bs is None:
        v = _ctor(s1)
        bs = NUMBER
        if v is not None:
            cbscale = v
    if len(words) >= 2:
        s2 = words[1]
    elif _ctor(s1) is None:
        s2 = s1
    else:
        s2 = "0.0"
    bz = _dic(s2, SCALINGS)
    if bz is not None:
        if bs != NUMBER:
            bz = bs
    else:
        v = _ctor(s2)
        bz = NUMBER
        if v is not None:
            cbzero = v
    return bs, bz, cbscale, cbzero


def parse_noise(text: str, default_i: float):
    """rg_lsets (CCDGAIN / CCDREAD): (reference value, input value, keyword)."""
    words = text.split()
    v = _ctor(words[0]) if words else None
    if v is not None:
        w = _ctor(words[1]) if len(words) > 1 else None
        return v, (f32(default_i) if w is None else w), None
    zero = f32(1.0) if default_i == 1.0 else f32(0.0)
    return zero, zero, (words[0] if words else "")


# ------------------------------------------------------------ regions

@dataclass
class LS:
    bsalg: str = "mean"
    bzalg: str = "mean"
    cbscale: np.float32 = f32(1.0)
    cbzero: np.float32 = f32(0.0)
    dnx: int = 31
    dny: int = 31
    maxnregions: int = 100
    maxiter: int = 10
    datamin: float | None = None
    datamax: float | None = None
    nreject: int = 0
    loreject: float | None = None
    hireject: float | None = None
    rgain: np.float32 = f32(1.0)
    igain: np.float32 = f32(1.0)
    rreadnoise: np.float32 = f32(0.0)
    ireadnoise: np.float32 = f32(0.0)
    sxshift: np.float32 = f32(0.0)
    syshift: np.float32 = f32(0.0)
    # per region
    rc1: list = field(default_factory=list)
    rc2: list = field(default_factory=list)
    rl1: list = field(default_factory=list)
    rl2: list = field(default_factory=list)
    xstep: list = field(default_factory=list)
    ystep: list = field(default_factory=list)
    st: dict = field(default_factory=dict)
    rnpts: list = field(default_factory=list)
    delete: list = field(default_factory=list)
    rbuf: np.ndarray | None = None
    ibuf: np.ndarray | None = None
    stderr: list = field(default_factory=list)
    tbscale: np.float32 = f32(1.0)
    tbzero: np.float32 = f32(0.0)
    tbserr: np.float32 = INDEFR
    tbzerr: np.float32 = INDEFR

    KEYS = ("rmean", "rmedian", "rmode", "rsigma", "rsky", "rskyerr", "rmag", "rmagerr",
            "imean", "imedian", "imode", "isigma", "isky", "iskyerr", "imag", "imagerr",
            "bscale", "bscaleerr", "bzero", "bzeroerr", "chi")

    @property
    def nregions(self) -> int:
        return len(self.rc1)

    def set_regions(self, regs):
        """rg_lrealloc on a new list: every statistic INDEF, none deleted."""
        regs = regs[: self.maxnregions]
        self.rc1 = [r[0] for r in regs]
        self.rc2 = [r[1] for r in regs]
        self.rl1 = [r[2] for r in regs]
        self.rl2 = [r[3] for r in regs]
        self.xstep = [r[4] for r in regs]
        self.ystep = [r[5] for r in regs]
        n = len(regs)
        self.st = {k: np.full(n, INDEFR, dtype=f32) for k in self.KEYS}
        self.rnpts = [INDEFI] * n
        self.delete = [NO] * n


def _gdim(s: str, ip: int, limit: int):
    """rg_lgdim: (ok, x1, x2, step, ip)."""
    x1, x2, step = 1, limit, 1
    n = len(s)

    def ch(i):
        return s[i] if i < n else ""

    while ch(ip) in (" ", "\t") and ch(ip):
        ip += 1
    if ch(ip) == "[":
        ip += 1
    while ch(ip) in (" ", "\t") and ch(ip):
        ip += 1
    v, nip = X._ctoi(s, ip)
    if v is not None:
        ip = nip
        x1 = max(1, min(v, limit))
        if ch(ip) == ":":
            ip += 1
            v, nip = X._ctoi(s, ip)
            if v is None:
                return False, x1, x2, step, ip
            ip = nip
            x2 = max(1, min(v, limit))
        else:
            x2 = x1
    elif ch(ip) == "-":
        x1, x2 = limit, 1
        ip += 1
        if ch(ip) == "*":
            ip += 1
    elif ch(ip) == "*":
        ip += 1
    while ch(ip) in (" ", "\t") and ch(ip):
        ip += 1
    if ch(ip) == ":":
        ip += 1
        v, nip = X._ctoi(s, ip)
        if v is None or v == 0:
            return False, x1, x2, step, ip
        step = v
        ip = nip
    if x1 > x2 and step > 0:
        step = -step
    while ch(ip) in (" ", "\t") and ch(ip):
        ip += 1
    if ch(ip) == ",":
        return True, x1, x2, step, ip + 1
    if ch(ip) == "]":
        return True, x1, x2, step, ip
    return False, x1, x2, step, ip


def gsections(section: str, ncols: int, nlines: int):
    """rg_lgsections: (x1, x2, xstep, y1, y2, ystep) or None."""
    ok, x1, x2, xs, ip = _gdim(section, 0, ncols)
    if not ok:
        return None
    ok, y1, y2, ys, ip = _gdim(section, ip, nlines)
    if not ok:
        return None
    return x1, x2, xs, y1, y2, ys


def _gargi(word: str):
    """gargi: the number at the start of the word ('2,file' is 2)."""
    import re
    m = re.match(r"[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?", word)
    if not m:
        return None
    return int(round(float(m.group(0).replace("d", "e").replace("D", "e"))))


def _grid(text, ncols, nlines, maxn):
    words = text.split()
    if len(words) < 3 or words[0] != "grid":
        return None
    nxs, nys = _gargi(words[1]), _gargi(words[2])
    if nxs is None or nys is None:
        return None
    if nxs * nys > maxn:
        v = math.sqrt(float(f32(f32(f32(maxn) * f32(ncols)) / f32(nlines))))
        nxs = int(math.floor(v + 0.5))
        nys = int(f32(f32(maxn) / f32(nxs)))
    nxcols = ncols // nxs
    nylines = nlines // nys
    jstart = 1 + (nlines - nys * nylines) // 2
    jend = jstart + (nys - 1) * nylines
    out = []
    for j in range(jstart, jend + 1, nylines):
        istart = 1 + (ncols - nxs * nxcols) // 2
        iend = istart + (nxs - 1) * nxcols
        for i in range(istart, iend + 1, nxcols):
            out.append((i, i + nxcols - 1, j, j + nylines - 1, 1, 1))
    return out


def _two_reals(line: str):
    words = line.split()
    if len(words) < 2:
        return None
    a, b = _ctor(words[0]), _ctor(words[1])
    if a is None or b is None:
        return None
    return a, b


def _box(ls: LS, xc, yc, ncols, nlines, ndim):
    x1 = int(f32(xc - f32(ls.dnx // 2)))
    x2 = x1 + ls.dnx - 1
    if ndim == 1:
        y1 = y2 = 1
    else:
        y1 = int(f32(yc - f32(ls.dny // 2)))
        y2 = y1 + ls.dny - 1
    if x1 >= 1 and x2 <= ncols and y1 >= 1 and y2 <= nlines:
        return (x1, x2, y1, y2, 1, 1)
    return None


def _gregions(ls: LS, text: str, ncols, nlines, ndim):
    """rg_lgregions: 'x y,' pairs, each followed by a comma."""
    out = []
    rest = text
    while len(out) < ls.maxnregions:
        head, sep, tail = rest.partition(",")
        if not sep:
            break
        xy = head.split()
        if len(xy) != 2:
            break
        x, y = _ctor(xy[0]), _ctor(xy[1])
        if x is None or y is None:
            break
        b = _box(ls, x, y, ncols, nlines, ndim)
        if b is not None:
            out.append(b)
        rest = tail
    return out


def _sregions(ls: LS, text: str, ncols, nlines):
    out = []
    for w in text.split():
        if len(out) >= ls.maxnregions:
            break
        sec = gsections(w, ncols, nlines)
        if sec is not None:
            out.append((sec[0], sec[1], sec[3], sec[4], sec[2], sec[5]))
    return out


def regions_for(ls: LS, text: str, files: list, ncols, nlines, ndim) -> int:
    """rg_lregions: a grid, 'x y,' pairs, sections, or the next file of the
    list (files consumed, one per reference image) of sections or else of
    x y centres."""
    out: list = []
    if text.strip():
        out = _grid(text, ncols, nlines, ls.maxnregions) or []
        if not out:
            out = _gregions(ls, text, ncols, nlines, ndim)
        if not out:
            out = _sregions(ls, text, ncols, nlines)
        if not out and files:
            name = files.pop(0)
            try:
                with open(name, encoding="utf-8", errors="replace") as fd:
                    lines = fd.read().splitlines()
            except OSError:
                lines = []
            for line in lines:
                if len(out) >= ls.maxnregions:
                    break
                out.extend(_sregions(ls, line, ncols, nlines)[: ls.maxnregions - len(out)])
            if not out:
                for line in lines:
                    if len(out) >= ls.maxnregions:
                        break
                    xy = _two_reals(line)
                    if xy is None:
                        continue
                    b = _box(ls, xy[0], xy[1], ncols, nlines, ndim)
                    if b is not None:
                        out.append(b)
    ls.set_regions(out)
    return ls.nregions


def read_phot(ls: LS, lines, ref: bool) -> int:
    """rg_lrphot: sky skyerr mag magerr per object."""
    rows = []
    maxnr = ls.maxnregions if ref else ls.nregions
    for line in lines:
        if len(rows) >= maxnr:
            break
        w = line.split()
        if len(w) < 4:
            continue
        v = [_ctor(x) for x in w[:4]]
        if any(x is None for x in v):
            continue
        rows.append(v)
    if ref:
        ls.set_regions([(INDEFI,) * 6] * len(rows))
    p = "r" if ref else "i"
    for k, (sky, skyerr, mag, magerr) in enumerate(rows):
        ls.st[p + "sky"][k] = sky
        ls.st[p + "skyerr"][k] = skyerr
        ls.st[p + "mag"][k] = mag
        ls.st[p + "magerr"][k] = magerr
    if not ref and len(rows) < ls.nregions:
        # sic: NREGIONS shrinks, the arrays stay as they were
        for k in ("rc1", "rc2", "rl1", "rl2", "xstep", "ystep", "rnpts", "delete"):
            setattr(ls, k, getattr(ls, k)[: len(rows)])
        ls.st = {k: v[: len(rows)] for k, v in ls.st.items()}
    return len(rows)


# ------------------------------------------------------------ statistics

def _simget(data, c1, c2, cstep, l1, l2, lstep):
    ncols = (c2 - c1) // cstep + 1 if cstep > 0 else -((c1 - c2) // cstep) + 1
    rows = []
    for j in range(l1, l2 + (1 if lstep > 0 else -1), lstep):
        row = data[j - 1]
        rows.append(np.array([row[c1 - 1 + i * cstep] for i in range(ncols)], dtype=f32))
    return np.concatenate(rows).astype(f32) if rows else np.zeros(0, dtype=f32)


def _trunc(v) -> int:
    return int(f32(v))


def limget(ls: LS, ref, img, rdim, idim, i, refname, imname) -> bool:
    """rg_limget: region i of both images into rbuf and ibuf."""
    ls.rbuf = None
    ls.ibuf = None
    nrimlines, nrimcols = ref.shape
    nimlines, nimcols = img.shape
    rc1, rc2, rl1, rl2 = ls.rc1[i], ls.rc2[i], ls.rl1[i], ls.rl2[i]
    xs, ys = ls.xstep[i], ls.ystep[i]
    ok = True
    nrcols = int((rc2 - rc1) / xs) + 1
    nrlines = int((rl2 - rl1) / ys) + 1
    if (rc1 < 1 or rc1 > nrimcols or rc2 < 1 or rc2 > nrimcols or rl1 > nrimlines
            or rl1 < 1 or rl2 < 1 or rl2 > nrimlines):
        ls.stderr.append(f"Reference region {i + 1}: {refname}[{rc1}:{rc2}:{xs},"
                         f"{rl1}:{rl2}:{ys}] is off image.")
        ok = False
    elif nrcols < 3 or (rdim == 2 and nrlines < 3):
        ls.stderr.append(f"Reference region {i + 1}: {refname}[{rc1}:{rc2}:{xs},"
                         f"{rl1}:{rl2}:{ys}] has too few points.")
        ok = False
    else:
        rbuf = _simget(ref, rc1, rc2, xs, rl1, rl2, ys)
        if rbuf.size < 9:
            ok = False
        else:
            ls.rbuf = rbuf
            ls.rnpts[i] = rbuf.size
            c1 = _trunc(f32(f32(rc1) + ls.sxshift))
            c2 = _trunc(f32(f32(rc2) + ls.sxshift))
            l1 = _trunc(f32(f32(rl1) + ls.syshift))
            l2 = _trunc(f32(f32(rl2) + ls.syshift))
            ncols = int((c2 - c1) / xs) + 1
            nlines = int((l2 - l1) / ys) + 1
            if (c1 < 1 or c1 > nimcols or c2 > nimcols or c2 < 1 or l1 > nimlines
                    or l1 < 1 or l2 < 1 or l2 > nimlines):
                ls.stderr.append(f"Input region {i + 1}: {imname}[{c1}:{c2}:{xs},"
                                 f"{l1}:{l2}:{ys}] is off image.")
                ok = False
            elif ncols < 3 or (idim == 2 and nlines < 3):
                ls.stderr.append(f"Input regions {i + 1}: {imname}[{c1}:{c2}:{xs},"
                                 f"{l1}:{l2}:{ys}] has too few points.")
                ok = False
            else:
                ibuf = _simget(img, c1, c2, xs, l1, l2, ys)
                if ibuf.size < 9:
                    ok = False
                else:
                    ls.ibuf = ibuf
    ls.delete[i] = NO if ok else BADREGION
    return ok


def lmode(a, npts, nmin=LMODE_NMIN, zrange=LMODE_ZRANGE, fzbin=LMODE_ZBIN,
          fzstep=LMODE_ZSTEP):
    """rg_lmode, a sorted; 1-based indices as in IRAF."""
    from .scombine import fp_equalr

    def A(k):
        return a[k - 1]

    if npts < nmin:
        if npts % 2 == 1:
            return f32(A(1 + npts // 2))
        return f32(f32(A(npts // 2) + A(1 + npts // 2)) / f32(2))
    x1 = max(1, int(f32(f32(f32(f32(npts) * f32(f32(1) - zrange)) / f32(2)) + f32(1))))
    x3 = min(npts, int(f32(f32(f32(f32(npts) * f32(zrange + f32(1))) / f32(2)) + f32(1))))
    if fp_equalr(A(x1), A(x3)):
        return f32(A(x1))
    zstep = f32(fzstep * f32(A(x3) - A(x1)))
    zbin = f32(fzbin * f32(A(x3) - A(x1)))
    nmax = 0
    x2 = x1
    y1 = f32(A(x1))
    mode = f32(0)
    while x2 < x3:
        while A(x1) < y1:
            x1 += 1
        y2 = f32(y1 + zbin)
        while x2 < x3 and A(x2) < y2:
            x2 += 1
        if x2 - x1 > nmax:
            nmax = x2 - x1
            if (x2 + x1) % 2 == 0:
                mode = f32(A((x2 + x1) // 2))
            else:
                mode = f32(f32(A((x2 + x1) // 2) + A((x2 + x1) // 2 + 1)) / f32(2))
        y1 = f32(y1 + zstep)
    return mode


def _side_stats(ls: LS, buf, i, p, gain, rnoise):
    st = ls.st
    npts = buf.size
    mean, sigma = X._awvg_sigma(buf)
    st[p + "mean"][i] = mean
    st[p + "sigma"][i] = f32(float(sigma) / math.sqrt(float(f32(npts))))
    s = np.sort(buf)
    if npts % 2 == 1:
        st[p + "median"][i] = s[npts // 2]
    else:
        st[p + "median"][i] = f32(f32(s[npts // 2 - 1] + s[npts // 2]) / f32(2))
    st[p + "mode"][i] = lmode(s, npts)
    r2 = f32(rnoise / gain)
    t = f32(f32(f32(max(mean, f32(0)) / gain) + f32(r2 * r2)) / f32(npts))
    sig = f32(math.sqrt(float(t)))
    st[p + "sigma"][i] = min(st[p + "sigma"][i], sig)


def _check_limits(ls: LS, buf, i, what):
    if ((ls.datamin is not None or ls.datamax is not None)
            and (ls.bsalg != "fit" or ls.bzalg != "fit")):
        dmin, dmax = buf.min(), buf.max()
        if ls.datamin is not None and dmin < f32(ls.datamin):
            ls.delete[i] = BADREGION
            ls.stderr.append(f"{what} region {i + 1} contains data < datamin")
        if ls.datamax is not None and dmax > f32(ls.datamax):
            ls.delete[i] = BADREGION
            ls.stderr.append(f"{what} region {i + 1} contains data > datamax")


def lgmmm(ls: LS, i):
    """rg_lgmmm: mean, median, mode and sigma of region i in both."""
    st = ls.st
    npts = ls.rnpts[i]
    if ls.rbuf is None or npts == INDEFI or npts <= 0:
        for k in ("rmean", "rmedian", "rmode", "rsigma", "imean", "imedian", "imode",
                  "isigma"):
            st[k][i] = f32(0)
        ls.delete[i] = BADREGION
        return
    _check_limits(ls, ls.rbuf, i, "Reference")
    _side_stats(ls, ls.rbuf, i, "r", ls.rgain, ls.rreadnoise)
    if ls.ibuf is None:
        for k in ("mean", "median", "mode", "sigma"):
            st["i" + k][i] = st["r" + k][i]
        ls.delete[i] = BADREGION
        return
    _check_limits(ls, ls.ibuf, i, "Input")
    _side_stats(ls, ls.ibuf, i, "i", ls.igain, ls.ireadnoise)


# ------------------------------------------------------------ the fits

def _dsum1(a):
    s = 0.0
    for v in a:
        s += float(v)
    return s


def _dsum2(a, b):
    s = 0.0
    for x, w in zip(a, b, strict=False):
        if w > 0:
            s += float(f32(x * w))
    return s


def _dsum3(a, b, c):
    s = 0.0
    for x, y, w in zip(a, b, c, strict=False):
        if w > 0:
            s += float(f32(f32(x * y) * w))
    return s


def lsqf0(x, y, w):
    """ll_0lsqf1: the weighted straight line. answers: [yincpt, eyincpt,
    slope, eslope, chi, rms]."""
    from .geomap import fp_equald
    with np.errstate(over="ignore", invalid="ignore"):
        sumyy = _dsum3(y, y, w)
        sumxx = _dsum3(x, x, w)
        sumxy = _dsum3(x, y, w)
        sumy = _dsum2(y, w)
        sumx = _dsum2(x, w)
    sumw = _dsum1(w)
    det = sumw * sumxx - sumx * sumx
    if fp_equald(0.0, det):
        return [INDEFR] * 6
    a = (sumw * sumxy - sumx * sumy) / det
    b = (sumxx * sumy - sumx * sumxy) / det
    ngood = 0
    ressq = f32(0)
    for xi, yi, wi in zip(x, y, w, strict=False):
        if wi > 0:
            ngood += 1
            d = float(yi) - (a * float(xi) + b)
            ressq = f32(float(ressq) + d * d)
    ans = [f32(b), f32(0), f32(a), f32(0), f32(0), f32(0)]
    wressq = f32(sumyy + a * (a * sumxx + (b * sumx - sumxy) * 2.0)
                 + b * (b * sumw - sumy * 2.0))
    if ngood <= 2:
        return ans
    if wressq >= 0:
        chi = f32(math.sqrt(float(f32(wressq / f32(ngood - 2)))))
        ans[4] = chi
        ans[3] = f32(float(chi) * math.sqrt(float(f32(sumw / abs(det)))))
        ans[1] = f32(float(chi) * math.sqrt(float(f32(sumxx / abs(det)))))
        ans[5] = f32(math.sqrt(float(f32(ressq / f32(ngood - 2)))))
    return ans


def lsqf1(x, y, xerr, yerr, weight, niter):
    """ll_lsqf1: the line with errors in both coordinates, iterated."""
    ans = lsqf0(x, y, weight)
    if ans[4] == INDEFR:
        return ans
    slope = ans[2]
    yint = ans[0]
    me1 = ans[4]
    n = len(x)
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(niter):
            msq = f32(slope * slope)
            bufr = np.zeros(n, dtype=f32)
            bufw = np.zeros(n, dtype=f32)
            bufx = np.zeros(n, dtype=f32)
            for j in range(n):
                if weight[j] <= 0:
                    continue
                wt = f32(yerr[j] + f32(msq * xerr[j]))
                wt = f32(1) if wt <= 0 else f32(f32(1) / wt)
                bufr[j] = f32(y[j] - f32(f32(slope * x[j]) + yint))
                bufw[j] = f32(weight[j] * wt)
                bufx[j] = f32(x[j] + f32(f32(f32(bufr[j] * slope) * xerr[j]) * wt))
            ans = lsqf0(bufx, bufr, bufw)
            if ans[4] == INDEFR:
                break
            if abs(f32(f32(me1 - ans[4]) / ans[4])) < f32(1e-5):
                break
            me1 = ans[4]
            slope = f32(slope + ans[2])
            yint = f32(yint + ans[0])
    ans[2] = slope
    ans[0] = yint
    return ans


def rlsqf1(x, y, xerr, yerr, weight, maxiter, ans, nreject, locut, hicut):
    """ll_rlsqf1: rejection cycles around ll_lsqf1; weight changed in place."""
    if (locut is None and hicut is None) or len(x) <= 2:
        return ans
    if ans[5] <= 0 or ans[4] == INDEFR:
        return ans
    niter = 0
    while True:
        lo = -MAX_REAL if locut is None else f32(-f32(locut) * ans[5])
        hi = MAX_REAL if hicut is None else f32(f32(hicut) * ans[5])
        nrej = 0
        for i in range(len(x)):
            if weight[i] <= 0:
                continue
            resid = f32(y[i] - f32(f32(ans[2] * x[i]) + ans[0]))
            if lo <= resid <= hi:
                continue
            weight[i] = f32(0)
            nrej += 1
        if nrej <= 0:
            break
        ans = lsqf1(x, y, xerr, yerr, weight, maxiter)
        if ans[4] == INDEFR or ans[5] <= 0:
            break
        niter += 1
        if niter >= nreject:
            break
    return ans


def llsqfit(ls: LS, i):
    """rg_llsqfit: bscale, bzero and errors from a fit of the pixels."""
    rbuf, ibuf = ls.rbuf, ls.ibuf
    npts = ls.rnpts[i]
    rgain, igain = ls.rgain, ls.igain
    rrn = f32(f32(ls.rreadnoise * ls.rreadnoise) / rgain)
    irn = f32(f32(ls.ireadnoise * ls.ireadnoise) / igain)
    rerr = ((rbuf + rrn).astype(f32) / rgain).astype(f32)
    ierr = ((ibuf + irn).astype(f32) / igain).astype(f32)
    dmin = -MAX_REAL if ls.datamin is None else f32(ls.datamin)
    dmax = MAX_REAL if ls.datamax is None else f32(ls.datamax)
    weight = np.where((rbuf < dmin) | (rbuf > dmax) | (ibuf < dmin) | (ibuf > dmax),
                      f32(0), f32(1)).astype(f32)
    ans = lsqf1(ibuf, rbuf, ierr, rerr, weight, ls.maxiter)
    if npts > 2 and ls.nreject > 0 and (ls.loreject is not None
                                        or ls.hireject is not None):
        ans = rlsqf1(ibuf, rbuf, ierr, rerr, weight, ls.maxiter, ans, ls.nreject,
                     ls.loreject, ls.hireject)
    return ans[2], ans[0], ans[3], ans[1], ans[4]


def _ratio_err(bscale, s1, v1, s2, v2):
    r1 = f32(s1 / v1)
    r2 = f32(s2 / v2)
    return f32(float(abs(bscale)) * math.sqrt(float(f32(f32(r1 * r1) + f32(r2 * r2)))))


def _hyp(a, b):
    return f32(math.sqrt(float(f32(f32(a * a) + f32(b * b)))))


def lbszfit(ls: LS, i):
    """rg_lbszfit: the pair of region i."""
    from .scombine import fp_equalr
    st = ls.st
    chi = INDEFR
    bzero = f32(0)
    bzerr = f32(0)
    bs = ls.bsalg
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if bs == NUMBER:
            bscale, bserr = ls.cbscale, f32(0)
        elif bs in ("mean", "median", "mode"):
            r, m = st["r" + bs][i], st["i" + bs][i]
            if fp_equalr(0.0, m):
                bscale, bserr = f32(1), f32(0)
            else:
                bscale = f32(r / m)
                bserr = f32(0) if fp_equalr(0.0, r) else _ratio_err(
                    bscale, st["rsigma"][i], r, st["isigma"][i], m)
        elif bs == "fit":
            bscale, bzero, bserr, bzerr, chi = llsqfit(ls, i)
        elif bs == "photometry":
            rm, im = st["rmag"][i], st["imag"][i]
            if rm == INDEFR or im == INDEFR:
                bscale, bserr = f32(1), f32(0)
            else:
                bscale = f32(10.0 ** float(f32(f32(im - rm) / f32(2.5))))
                re, ie = st["rmagerr"][i], st["imagerr"][i]
                if re == INDEFR or ie == INDEFR:
                    bserr = f32(0)
                else:
                    bserr = f32(math.log(10.0) * float(f32(0.4)) * float(bscale)
                                * math.sqrt(float(f32(f32(re * re) + f32(ie * ie)))))
        else:
            bscale, bserr = f32(1), f32(0)
        bz = ls.bzalg
        if bz == NUMBER:
            bzero, bzerr, chi = ls.cbzero, f32(0), INDEFR
        elif bz in ("mean", "median", "mode"):
            if bs == NUMBER:
                bzero = f32(st["r" + bz][i] - st["i" + bz][i])
                bzerr = _hyp(st["rsigma"][i], st["isigma"][i])
            else:
                bzero, bzerr = f32(0), f32(0)
            chi = INDEFR
        elif bz == "fit":
            if bs == NUMBER:
                _, bzero, _, bzerr, chi = llsqfit(ls, i)
        elif bz == "photometry":
            rs, isk = st["rsky"][i], st["isky"][i]
            if rs == INDEFR or isk == INDEFR:
                bzero, bzerr = f32(0), f32(0)
            else:
                bzero = f32(rs - f32(bscale * isk))
                rse, ise = st["rskyerr"][i], st["iskyerr"][i]
                if rse == INDEFR or ise == INDEFR:
                    bzerr = f32(0)
                else:
                    t = f32(f32(rse * rse) + f32(f32(bserr * bserr) * f32(isk * isk)))
                    t = f32(t + f32(f32(bscale * bscale) * f32(ise * ise)))
                    bzerr = f32(math.sqrt(float(t)))
            chi = INDEFR
        else:
            bzero, bzerr, chi = f32(0), f32(0), INDEFR
    st["bscale"][i] = bscale
    st["bzero"][i] = bzero
    st["bscaleerr"][i] = bserr
    st["bzeroerr"][i] = bzerr
    st["chi"][i] = chi


def _dw(err):
    if err <= 0:
        return 1.0
    e = f32(err * err)
    return 1.0 / float(e)


def avstats(s, bserr, bzerr, ngood):
    """rg_avstats: (avbscale, avbzero, avbserr, avbzerr)."""
    sb, sz, swb, swz, sbe, sze = s
    if ngood <= 0:
        return f32(1), f32(0), INDEFR, INDEFR
    avbscale = f32(sb / swb)
    if ngood > 1:
        d = sb / swb
        v = f32(ngood * (sbe / swb - d * d) / (ngood - 1))
        avbserr = f32(math.sqrt(float(v))) if v >= 0 else f32(0)
    else:
        avbserr = f32(bserr)
    avbzero = f32(sz / swz)
    if ngood > 1:
        d = sz / swz
        v = f32(ngood * (sze / swz - d * d) / (ngood - 1))
        avbzerr = f32(math.sqrt(float(v))) if v >= 0 else f32(0)
    else:
        avbzerr = f32(bzerr)
    return avbscale, avbzero, avbserr, avbzerr


def _lsigma(a, dele, mean):
    s = 0.0
    n = 0
    for v, d in zip(a, dele, strict=False):
        if d != NO or v == INDEFR:
            continue
        r = f32(v - mean)
        s += float(f32(r * r))
        n += 1
    if n <= 1 or s <= 0:
        return f32(0)
    return f32(math.sqrt(float(f32(s / (n - 1)))))


def ravstats(ls: LS, s, bserr, bzerr, av, ngood):
    """rg_ravstats: reject regions whose pair is far from the average."""
    st = ls.st
    s = list(s)
    avbscale, avbzero, avbserr, avbzerr = av
    nrej = 0
    while True:
        sigb = _lsigma(st["bscale"], ls.delete, avbscale)
        if sigb <= 0:
            break
        sigz = _lsigma(st["bzero"], ls.delete, avbzero)
        if sigz <= 0:
            break
        if ls.loreject is None:
            lob = loz = -MAX_REAL
        else:
            lob = f32(-sigb * f32(ls.loreject))
            loz = f32(-sigz * f32(ls.loreject))
        if ls.hireject is None:
            hib = hiz = MAX_REAL
        else:
            hib = f32(sigb * f32(ls.hireject))
            hiz = f32(sigz * f32(ls.hireject))
        nbad = 0
        for i in range(ls.nregions):
            if ls.delete[i] != NO:
                continue
            bscale = st["bscale"][i]
            if bscale == INDEFR:
                continue
            bzero = st["bzero"][i]
            if bzero == INDEFR:
                continue
            bserr = st["bscaleerr"][i]
            bsr = f32(bscale - avbscale)
            bzerr = st["bzeroerr"][i]
            bzr = f32(bzero - avbzero)
            if lob <= bsr <= hib and loz <= bzr <= hiz:
                continue
            dw = _dw(bserr)
            s[0] -= dw * float(bscale)
            s[4] -= dw * float(bscale) * float(bscale)
            s[2] -= dw
            dw = _dw(bzerr)
            s[1] -= dw * float(bzero)
            s[5] -= dw * float(bzero) * float(bzero)
            s[3] -= dw
            nbad += 1
            ls.delete[i] = BADSIGMA
            ngood -= 1
        if nbad <= 0:
            break
        avbscale, avbzero, avbserr, avbzerr = avstats(s, bserr, bzerr, ngood)
        if ngood <= 0:
            break
        nrej += 1
        if nrej >= ls.nreject:
            break
    return (avbscale, avbzero, avbserr, avbzerr), ngood


def bszavg(ls: LS, av):
    """rg_lbszavg: for the mean, median and mode, a line through the
    regions' statistics."""
    bs, bz = ls.bsalg, ls.bzalg
    st = ls.st
    for kind in ("mean", "median", "mode"):
        if bs == kind or bz == kind:
            break
    else:
        return av
    n = ls.nregions
    x, y = st["i" + kind], st["r" + kind]
    weight = np.array([f32(0) if (x[i] == INDEFR or y[i] == INDEFR or ls.delete[i] != NO)
                       else f32(1) for i in range(n)], dtype=f32)
    with np.errstate(over="ignore", invalid="ignore"):
        ans = lsqf1(x, y, st["isigma"], st["rsigma"], weight, ls.maxiter)
        if n > 2 and ls.nreject > 0 and (ls.loreject is not None
                                         or ls.hireject is not None):
            ans = rlsqf1(x, y, st["isigma"], st["rsigma"], weight, ls.maxiter, ans,
                         ls.nreject, ls.loreject, ls.hireject)
            for i in range(n):
                if weight[i] <= 0 and ls.delete[i] == NO:
                    ls.delete[i] = BADSIGMA
    if ans[4] == INDEFR:
        return av
    if bs == kind and bz == kind:
        return ans[2], ans[0], ans[3], ans[1]
    if bs == kind:
        return ans[2], av[1], ans[3], av[3]
    return av


def scale(ls: LS, ref, img, rdim, idim, refname, imname):
    """rg_scale: every region's pair, then their weighted average."""
    s = [0.0] * 6
    ngood = 0
    bserr = bzerr = f32(0)
    st = ls.st
    for i in range(ls.nregions):
        if ref is not None:
            ok = limget(ls, ref, img, rdim, idim, i, refname, imname)
            lgmmm(ls, i)
            if not ok:
                continue
        lbszfit(ls, i)
        bscale, bzero = st["bscale"][i], st["bzero"][i]
        bserr, bzerr = st["bscaleerr"][i], st["bzeroerr"][i]
        if ls.delete[i] == NO and bserr != INDEFR and bzerr != INDEFR:
            dw = _dw(bserr)
            s[0] += dw * float(bscale)
            s[4] += dw * float(bscale) * float(bscale)
            s[2] += dw
            dw = _dw(bzerr)
            s[1] += dw * float(bzero)
            s[5] += dw * float(bzero) * float(bzero)
            s[3] += dw
            ngood += 1
    # sic: the bscale error is handed in for the bzero error too
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        av = avstats(s, bserr, bserr, ngood)
        if ngood > 2 and ls.nreject > 0 and (ls.loreject is not None
                                             or ls.hireject is not None):
            av, ngood = ravstats(ls, s, bserr, bzerr, av, ngood)
    if ngood > 1:
        av = bszavg(ls, av)
    ls.tbscale, ls.tbzero, ls.tbserr, ls.tbzerr = av
    return av


# ------------------------------------------------------------ database

def _g(v) -> str:
    return X._g(None if v == INDEFR else v)


def db_record(ls: LS, record, image, refimage) -> str:
    """rg_ldbparams, rg_lwreg, rg_ldbtscale."""
    from . import iraffmt
    out = [f"\n# {iraffmt.cnvtime()}\nbegin\t{record}\n\tinput\t\t{image}\n"
           f"\treference\t{refimage}\n\tnregions\t{ls.nregions}\n"]
    st = ls.st
    for i in range(ls.nregions):
        rc1, rc2, rl1, rl2 = ls.rc1[i], ls.rc2[i], ls.rl1[i], ls.rl2[i]

        def sh(v, d):
            return INDEFI if v == INDEFI else _trunc(f32(f32(v) + d))

        c1, c2 = sh(rc1, ls.sxshift), sh(rc2, ls.sxshift)
        l1, l2 = sh(rl1, ls.syshift), sh(rl2, ls.syshift)
        tail = (f"  {_g(st['bscale'][i])} {_g(st['bzero'][i])}  "
                f"{_g(st['bscaleerr'][i])} {_g(st['bzeroerr'][i])}  "
                f"{'' if ls.delete[i] == NO else '[Rejected/Deleted]'}\n")
        if rc1 == INDEFI or c1 == INDEFI:
            out.append("\t[INDEF] [INDEF]" + tail)
        else:
            out.append(f"\t[{rc1}:{rc2},{rl1}:{rl2}] [{c1}:{c2},{l1}:{l2}]" + tail)
    out.append(f"\tbscale\t\t{_g(ls.tbscale)}\n\tbzero\t\t{_g(ls.tbzero)}\n"
               f"\tbserr\t\t{_g(ls.tbserr)}\n\tbzerr\t\t{_g(ls.tbzerr)}\n")
    return "".join(out)


def text_record(image, bscale, bzero, bserr, bzerr) -> str:
    return f"{image}  {_g(bscale)} {_g(bzero)}  {_g(bserr)} {_g(bzerr)}\n"


def apply(data, bscale, bzero):
    """altmr: data * bscale + bzero, in real."""
    return (np.asarray(data, dtype=f32) * f32(bscale) + f32(bzero)).astype(f32)
