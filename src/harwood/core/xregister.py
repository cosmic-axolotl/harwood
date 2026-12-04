"""IRAF's xregister (images.immatch), the non-interactive mode, ported.

From iraf-community 2.18, pkg/images/immatch/src/xregister: t_xregister.x
(the loop over images, the overlap), rgxcorr.x (the discrete, difference and
Fourier cross-correlations, the region buffers, the Laplacian), rgxfit.x (the
peak: maximum, centroid, sawtooth, parabola), rgxregions.x, rgxtransform.x,
rgxdbio.x, rgxbckgrd.x and rgximshift.x; from pkg/images/lib, rgbckgrd.x (the
background: mean, median and plane with one rejection pass, the border, the
cosine bell) and rgfft.x (the FFT of Numerical Recipes' fourn, in single
precision with double twiddles). arbpix's spline3 (iicbsp) for the sawtooth.

Everything is single precision where IRAF's is: the sums run in the order the
SPP loops run them, so the shifts come out as IRAF prints them. The kernels
are plain loops for numba (core.jit).

The interactive mode (the image and graphics cursors) is not ported; the
`mark` peak function is the centroid outside it, as in IRAF.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import gsurfit as gs
from . import iraffmt
from .asi import Interpolant
from .jit import jit

f32 = np.float32
PI_D = 3.1415926535897932385

INDEFR = f32(1.6e38)
MAX_REAL = f32(3.4028235e38)
PI = 3.1415926535897932385           # math.h: double (more digits than a real)

CFUNCS = ("discrete", "fourier", "difference", "file")
BACKGROUNDS = ("none", "mean", "median", "plane")
FILTERS = ("none", "laplace")
PFUNCS = ("none", "centroid", "sawtooth", "parabola", "mark")
MAX_NREGIONS = 100
MAX_NREF = 3


class XregisterError(ValueError):
    pass


@dataclass
class Region:
    rc1: int
    rc2: int
    rl1: int
    rl2: int
    rzero: f32 | None = None
    rxslope: f32 | None = None
    ryslope: f32 | None = None
    xshift: f32 | None = None
    yshift: f32 | None = None


@dataclass
class XC:
    """The cross-correlation structure (xregister.h), as rg_xgpars fills it."""

    cfunc: str = "discrete"
    xlag: int = 0
    ylag: int = 0
    dxlag: int | None = 0
    dylag: int | None = 0
    background: str = "none"
    border: int | None = None
    loreject: float | None = None
    hireject: float | None = None
    apodize: float = 0.0
    filter: str = "none"
    xwindow: int = 11
    ywindow: int = 11
    pfunc: str = "centroid"
    xcbox: int = 5
    ycbox: int = 5
    regions: list[Region] = field(default_factory=list)
    nrefpts: int = 0
    xref: list = field(default_factory=lambda: [f32(0)] * MAX_NREF)
    yref: list = field(default_factory=lambda: [f32(0)] * MAX_NREF)
    transform: list = field(default_factory=lambda: [f32(1), f32(0), f32(0),
                                                     f32(0), f32(1), f32(0)])
    txshift: f32 = f32(0)
    tyshift: f32 = f32(0)
    image: str = ""
    refimage: str = ""
    record: str = ""
    stderr: list = field(default_factory=list)

    def __post_init__(self):
        # rg_xgpars: the windows and boxes are made odd.
        for name in ("xwindow", "ywindow", "xcbox", "ycbox"):
            v = int(getattr(self, name))
            setattr(self, name, v + 1 if v % 2 == 0 else v)
        if self.loreject is not None:
            self.loreject = f32(self.loreject)
        if self.hireject is not None:
            self.hireject = f32(self.hireject)
        self.apodize = f32(self.apodize)

    def indef(self):
        """rg_xindefr: after each image."""
        for r in self.regions:
            r.rzero = r.rxslope = r.ryslope = r.xshift = r.yshift = None
        self.txshift = f32(0)
        self.tyshift = f32(0)


# ------------------------------------------------------------------ names

def cluster_name(name: str) -> str:
    """imgcluster then fnldir: the image's name without section and directory."""
    text = str(name)
    while text.endswith("]") and "[" in text:
        text = text[:text.rindex("[")]
    return text.replace("\\", "/").rsplit("/", 1)[-1]


# ------------------------------------------------------------------ regions

def _ctoi(s: str, ip: int):
    """ctoi: leading blanks, an optional sign, digits. (value, ip) or (None, ip)."""
    i = ip
    while i < len(s) and s[i] in " \t":
        i += 1
    j = i
    neg = False
    if j < len(s) and s[j] in "+-":
        neg = s[j] == "-"
        j += 1
    k = j
    while k < len(s) and s[k].isdigit():
        k += 1
    if k == j:
        return None, ip
    v = int(s[j:k])
    return (-v if neg else v), k


def _gdim(s: str, ip: int, limit: int):
    """rg_xgdim: one subscript. (status, x1, x2, ip)."""
    x1, x2 = 1, limit
    n = len(s)

    def ch(i):
        return s[i] if i < n else ""

    while ch(ip) in (" ", "\t") and ch(ip):
        ip += 1
    if ch(ip) == "[":
        ip += 1
    while ch(ip) in (" ", "\t") and ch(ip):
        ip += 1
    v, nip = _ctoi(s, ip)
    if v is not None:
        ip = nip
        x1 = max(1, min(v, limit))
        if ch(ip) == ":":
            ip += 1
            v, nip = _ctoi(s, ip)
            if v is None:
                return False, x1, x2, ip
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
        v, nip = _ctoi(s, ip)
        if v is None or v == 0:
            return False, x1, x2, ip
        ip = nip
    while ch(ip) in (" ", "\t") and ch(ip):
        ip += 1
    if ch(ip) == ",":
        return True, x1, x2, ip + 1
    if ch(ip) == "]":
        return True, x1, x2, ip
    return False, x1, x2, ip


def gsections(section: str, ncols: int, nlines: int):
    """rg_xgsections: (x1, x2, y1, y2) or None."""
    ok, x1, x2, ip = _gdim(section, 0, ncols)
    if not ok:
        return None
    ok, y1, y2, ip = _gdim(section, ip, nlines)
    if not ok:
        return None
    return x1, x2, y1, y2


def _grid(text: str, ncols: int, nlines: int):
    """rg_xgrid: 'grid nx ny'. None when the string is not a grid."""
    words = text.split()
    try:
        if len(words) < 3 or words[0] != "grid":
            return None
        nxs, nys = int(words[1]), int(words[2])
    except ValueError:
        return None
    if nxs * nys > MAX_NREGIONS:
        nxs = int(np.floor(np.sqrt(f32(MAX_NREGIONS) * f32(ncols) / f32(nlines))
                           + f32(0.5)))
        nys = int(f32(MAX_NREGIONS) / f32(nxs))
    nxcols = ncols // nxs
    nylines = nlines // nys
    jstart = 1 + (nlines - nys * nylines) // 2
    jend = jstart + (nys - 1) * nylines
    out = []
    for j in range(jstart, jend + 1, nylines):
        istart = 1 + (ncols - nxs * nxcols) // 2
        iend = istart + (nxs - 1) * nxcols
        for i in range(istart, iend + 1, nxcols):
            out.append(Region(i, i + nxcols - 1, j, j + nylines - 1))
    return out


def _words_regions(words, ncols, nlines, out):
    for w in words:
        if len(out) >= MAX_NREGIONS:
            break
        sec = gsections(w, ncols, nlines)
        if sec is not None:
            out.append(Region(sec[0], sec[1], sec[2], sec[3]))


def regions_for(text: str, files: list, ncols: int, nlines: int) -> list[Region]:
    """rg_xregions: a grid, a list of sections, or the next file of the list
    (files is consumed, one file per reference image)."""
    if not text:
        return []
    g = _grid(text, ncols, nlines)
    if g:
        return g
    out: list[Region] = []
    _words_regions(text.split(), ncols, nlines, out)
    if out:
        return out
    if files:
        name = files.pop(0)
        try:
            with open(name, encoding="utf-8", errors="replace") as fd:
                for line in fd:
                    if len(out) >= MAX_NREGIONS:
                        break
                    _words_regions(line.split(), ncols, nlines, out)
        except OSError:
            return []
    return out


# -------------------------------------------------------------- transforms

def _scan_reals(line: str, n: int):
    vals = []
    for w in line.split()[:n]:
        v = iraffmt.ctod(w)
        if v is None:
            break
        vals.append(f32(v))
    return vals


def read_reference_points(xc: XC, path) -> None:
    """rg_gxtransform for one file: up to three reference points."""
    xc.xref = [f32(0)] * MAX_NREF
    xc.yref = [f32(0)] * MAX_NREF
    try:
        fd = open(path, encoding="utf-8", errors="replace")
    except OSError:
        xc.nrefpts = 0
        return None
    vals: list = []
    for line in fd:
        vals = _scan_reals(line, 6)
        if len(vals) >= 2:
            break
    n = len(vals)
    if n == 2:
        xc.xref[0], xc.yref[0] = vals[0], vals[1]
        xc.nrefpts = 1
    elif n == 4:
        xc.xref[0], xc.yref[0], xc.xref[1], xc.yref[1] = vals[:4]
        xc.nrefpts = 2
    elif n == 6:
        xc.xref[0], xc.yref[0], xc.xref[1], xc.yref[1], xc.xref[2], xc.yref[2] = vals
        xc.nrefpts = 2               # sic: IRAF keeps two of the three
    else:
        xc.nrefpts = 0
    return fd


def _xshift_coeff(xref, yref, xlist, ylist):
    return [f32(1), f32(0), f32(xref[0] - xlist[0]), f32(0), f32(1),
            f32(yref[0] - ylist[0])]


def _posangle(x, y) -> f32:
    """rg_xposangle."""
    if gs_fp_equalr(y, f32(0)):
        return f32(0) if x > 0 else (f32(PI) if x < 0 else f32(0))
    if gs_fp_equalr(x, f32(0)):
        return f32(PI / 2.0) if y > 0 else (f32(3.0 * PI / 2.0) if y < 0 else f32(0))
    t = math.atan(float(f32(y / x)))
    if x > 0 and y > 0:
        return f32(t)
    if x > 0 and y < 0:
        return f32(2.0 * PI + t)
    return f32(PI + t)


def _twostar(xref, yref, xlist, ylist):
    dxlis = f32(xlist[1] - xlist[0])
    dylis = f32(ylist[1] - ylist[0])
    dxref = f32(xref[1] - xref[0])
    dyref = f32(yref[1] - yref[0])
    rot = f32(_posangle(dxref, dyref) - _posangle(dxlis, dylis))
    cosrot = f32(math.cos(float(rot)))
    sinrot = f32(math.sin(float(rot)))
    mag = f32(dxlis * dxlis + dylis * dylis)
    if mag <= 0:
        mag = f32(0)
    else:
        mag = f32(np.sqrt(f32(f32(dxref * dxref + dyref * dyref) / mag)))
    mc, ms = f32(mag * cosrot), f32(mag * sinrot)
    return [mc, f32(-ms), f32(f32(xref[0] - f32(mc * xlist[0])) + f32(ms * ylist[0])),
            ms, mc, f32(f32(yref[0] - f32(ms * xlist[0])) - f32(mc * ylist[0]))]


def _threestar(xref, yref, xl, yl):
    dx23, dx13, dx12 = f32(xl[1] - xl[2]), f32(xl[0] - xl[2]), f32(xl[0] - xl[1])
    dy23, dy13, dy12 = f32(yl[1] - yl[2]), f32(yl[0] - yl[2]), f32(yl[0] - yl[1])
    det = f32(f32(f32(xl[0] * dy23) - f32(xl[1] * dy13)) + f32(xl[2] * dy12))
    if gs_fp_equalr(det, f32(0)):
        return _twostar(xref, yref, xl, yl)

    def lin(r):
        a = f32(f32(f32(f32(r[0] * dy23) - f32(r[1] * dy13)) + f32(r[2] * dy12)) / det)
        b = f32(f32(f32(f32(-r[0] * dx23) + f32(r[1] * dx13)) - f32(r[2] * dx12)) / det)
        c = f32(f32(f32(f32(r[0] * f32(f32(xl[1] * yl[2]) - f32(xl[2] * yl[1])))
                        + f32(r[1] * f32(f32(yl[0] * xl[2]) - f32(xl[0] * yl[2]))))
                    + f32(r[2] * f32(f32(xl[0] * yl[1]) - f32(yl[0] * xl[1])))) / det)
        return [a, b, c]

    return lin(xref) + lin(yref)


def read_image_points(xc: XC, fd) -> None:
    """rg_xtransform: the input image's points, and the transformation."""
    nref = xc.nrefpts
    x = [f32(0)] * MAX_NREF
    y = [f32(0)] * MAX_NREF
    vals: list = []
    while nref > 0:
        line = fd.readline()
        if not line:
            break
        vals = _scan_reals(line, 6)
        for k, v in enumerate(vals):
            (x if k % 2 == 0 else y)[k // 2] = v
        if len(vals) >= 2 * nref:
            break
    if len(vals) < 2 * nref or nref == 0:
        xc.transform = _xshift_coeff(xc.xref, xc.yref, xc.xref, xc.yref)
    elif nref == 1:
        xc.transform = _xshift_coeff(x, y, xc.xref, xc.yref)
    elif nref == 2:
        xc.transform = _twostar(x, y, xc.xref, xc.yref)
    else:
        xc.transform = _threestar(x, y, xc.xref, xc.yref)


def etransform(xc: XC, xin, yin):
    t = xc.transform
    xin, yin = f32(xin), f32(yin)
    return (f32(f32(f32(t[0] * xin) + f32(t[1] * yin)) + t[2]),
            f32(f32(f32(t[3] * xin) + f32(t[4] * yin)) + t[5]))


def gs_fp_equalr(x, y) -> bool:
    from .scombine import fp_equalr

    return fp_equalr(x, y)


# ------------------------------------------------------------ the kernels

@jit
def _asum(a):
    s = np.float32(0.0)
    for i in range(a.size):
        s = s + a.flat[i]
    return s


@jit
def _xconv(ref, image, xwindow, ywindow):
    """rg_xconv: the normalized cross-correlation over the lags."""
    nrl, nrc = ref.shape
    n = np.float32(nrc * nrl)
    s = np.float32(0.0)
    for j in range(nrl):
        for i in range(nrc):
            s = s + ref[j, i]
    meanr = s / n
    facr = np.float32(0.0)
    for j in range(nrl):
        for i in range(nrc):
            d = ref[j, i] - meanr
            facr = facr + d * d
    if facr <= 0:
        facr = np.float32(1.0)
    else:
        facr = np.sqrt(facr)
    xcor = np.zeros((ywindow, xwindow), dtype=np.float32)
    for ly in range(ywindow):
        for lx in range(xwindow):
            meani = np.float32(0.0)
            for j in range(nrl):
                for i in range(nrc):
                    meani = meani + image[j + ly, i + lx]
            meani = meani / n
            faci = np.float32(0.0)
            sm = np.float32(0.0)
            for j in range(nrl):
                for i in range(nrc):
                    d = image[j + ly, i + lx] - meani
                    faci = faci + d * d
                    sm = sm + (ref[j, i] - meanr) * d
            if faci <= 0:
                faci = np.float32(1.0)
            else:
                faci = np.sqrt(faci)
            xcor[ly, lx] = sm / facr / faci
    return xcor


@jit
def _xdiff(ref, image, xwindow, ywindow):
    """rg_xdiff: one minus the summed absolute differences over their largest."""
    nrl, nrc = ref.shape
    n = np.float32(nrc * nrl)
    s = np.float32(0.0)
    for j in range(nrl):
        for i in range(nrc):
            s = s + ref[j, i]
    meanr = s / n
    xcor = np.zeros((ywindow, xwindow), dtype=np.float32)
    for ly in range(ywindow):
        for lx in range(xwindow):
            meani = np.float32(0.0)
            for j in range(nrl):
                for i in range(nrc):
                    meani = meani + image[j + ly, i + lx]
            meani = meani / n
            sm = np.float32(0.0)
            for j in range(nrl):
                for i in range(nrc):
                    sm = sm + abs((ref[j, i] - meanr) - (image[j + ly, i + lx] - meani))
            xcor[ly, lx] = sm
    cormax = xcor[0, 0]
    cormin = xcor[0, 0]
    for ly in range(ywindow):
        for lx in range(xwindow):
            v = xcor[ly, lx]
            if v < cormin:
                cormin = v
            elif v > cormax:
                cormax = v
    for ly in range(ywindow):
        for lx in range(xwindow):
            xcor[ly, lx] = -(xcor[ly, lx] / cormax - np.float32(1.0))
    return xcor


@jit
def _laplace(data):
    """rg_xlaplace with rho 1: the 3x3 Laplacian, edges replicated (acnvr)."""
    ny, nx = data.shape
    k = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
                 dtype=np.float32)
    out = np.zeros((ny, nx), dtype=np.float32)
    for j in range(ny):
        for r in range(3):
            jj = min(max(j + r - 1, 0), ny - 1)
            k1, k2, k3 = k[r, 0], k[r, 1], k[r, 2]
            for i in range(nx):
                a = data[jj, max(i - 1, 0)]
                b = data[jj, i]
                c = data[jj, min(i + 1, nx - 1)]
                out[j, i] = out[j, i] + k1 * a + k2 * b + k3 * c
    return out


@jit
def _apodize(data, apodize):
    """rg_apodize forward: a cosine bell over the apodize fraction of each end."""
    ny, nx = data.shape
    nxp = int(apodize * np.float32(nx))
    nyp = int(apodize * np.float32(ny))
    for j in range(ny):
        for i in range(1, nxp + 1):
            f = np.float32((1.0 - math.cos(PI_D * np.float64(np.float32(i - 1))
                                           / np.float64(np.float32(nxp)))) / 2.0)
            data[j, i - 1] = f * data[j, i - 1]
            data[j, nx - i] = f * data[j, nx - i]
    for i in range(nx):
        for j in range(1, nyp + 1):
            f = np.float32((1.0 - math.cos(PI_D * np.float64(np.float32(j - 1))
                                           / np.float64(np.float32(nyp)))) / 2.0)
            data[j - 1, i] = f * data[j - 1, i]
            data[ny - j, i] = f * data[ny - j, i]


@jit
def _subtract(data, zero, xslope, yslope):
    """rg_subtract."""
    ny, nx = data.shape
    for j in range(ny):
        yd = yslope * np.float32(j + 1)
        for i in range(nx):
            data[j, i] = data[j, i] - zero - xslope * np.float32(i + 1) - yd


@jit
def _fourn(data, n1, n2, ndim, isign):
    """rg_fourn: Numerical Recipes' fourn on the interleaved real array (data[0]
    is IRAF's data[1])."""
    ntot = n1 * n2 if ndim == 2 else n1
    nprev = 1
    for idim in range(ndim):
        n = n1 if idim == 0 else n2
        nrem = ntot // (n * nprev)
        ip1 = 2 * nprev
        ip2 = ip1 * n
        ip3 = ip2 * nrem
        i2rev = 1
        for i2 in range(1, ip2 + 1, ip1):
            if i2 < i2rev:
                for i1 in range(i2, i2 + ip1 - 1, 2):
                    for i3 in range(i1, ip3 + 1, ip2):
                        i3rev = i2rev + i3 - i2
                        tempr = data[i3 - 1]
                        tempi = data[i3]
                        data[i3 - 1] = data[i3rev - 1]
                        data[i3] = data[i3rev]
                        data[i3rev - 1] = tempr
                        data[i3rev] = tempi
            pibit = ip2 // 2
            while pibit >= ip1 and i2rev > pibit:
                i2rev = i2rev - pibit
                pibit = pibit // 2
            i2rev = i2rev + pibit
        ifp1 = ip1
        while ifp1 < ip2:
            ifp2 = 2 * ifp1
            theta = isign * 6.28318530717959 / np.float64(ifp2 // ip1)
            d = math.sin(0.5 * theta)
            wpr = d * d * -2.0
            wpi = math.sin(theta)
            wr = 1.0
            wi = 0.0
            for i3 in range(1, ifp1 + 1, ip1):
                fwr = np.float32(wr)
                fwi = np.float32(wi)
                for i1 in range(i3, i3 + ip1 - 1, 2):
                    for i2 in range(i1, ip3 + 1, ifp2):
                        k1 = i2
                        k2 = k1 + ifp1
                        tempr = fwr * data[k2 - 1] - fwi * data[k2]
                        tempi = fwr * data[k2] + fwi * data[k2 - 1]
                        data[k2 - 1] = data[k1 - 1] - tempr
                        data[k2] = data[k1] - tempi
                        data[k1 - 1] = data[k1 - 1] + tempr
                        data[k1] = data[k1] + tempi
                wtemp = wr
                wr = wr * wpr - wi * wpi + wr
                wi = wi * wpr + wtemp * wpi + wi
            ifp1 = ifp2
        nprev = n * nprev


@jit
def _mulfft(f, nx, ny):
    """rg_mulfft in place (fft1 and fft2 are the same array in IRAF): the
    transform of the cross-correlation from the two packed transforms. nx is
    the row length in reals; f[(j-1)*nx + i-1] is IRAF's fft[i,j]."""
    c1 = np.float32(0.5)
    c2 = np.float32(-0.5)
    nxd2p2 = nx // 2 + 2
    nxp2 = nx + 2
    nxp3 = nx + 3
    nyd2p1 = ny // 2 + 1
    nyp2 = ny + 2

    def ix(i, j):
        return (j - 1) * nx + i - 1

    h1r = f[ix(1, 1)]
    h2r = f[ix(2, 1)]
    f[ix(1, 1)] = h1r * h2r
    f[ix(2, 1)] = np.float32(0.0)
    for i in range(3, nxd2p2 + 1, 2):
        h2r = c1 * (f[ix(i, 1)] + f[ix(nxp2 - i, 1)])
        h2i = c1 * (f[ix(i + 1, 1)] - f[ix(nxp3 - i, 1)])
        h1r = -c2 * (f[ix(i + 1, 1)] + f[ix(nxp3 - i, 1)])
        h1i = c2 * (f[ix(i, 1)] - f[ix(nxp2 - i, 1)])
        f[ix(i, 1)] = h1r * h2r + h1i * h2i
        f[ix(i + 1, 1)] = h1i * h2r - h2i * h1r
        f[ix(nxp2 - i, 1)] = f[ix(i, 1)]
        f[ix(nxp3 - i, 1)] = -f[ix(i + 1, 1)]
    if ny < 2:
        return
    for i in range(2, nyd2p1 + 1):
        h2r = c1 * (f[ix(1, i)] + f[ix(1, nyp2 - i)])
        h2i = c1 * (f[ix(2, i)] - f[ix(2, nyp2 - i)])
        h1r = -c2 * (f[ix(2, i)] + f[ix(2, nyp2 - i)])
        h1i = c2 * (f[ix(1, i)] - f[ix(1, nyp2 - i)])
        f[ix(1, i)] = h1r * h2r + h1i * h2i
        f[ix(2, i)] = h1i * h2r - h2i * h1r
        f[ix(1, nyp2 - i)] = f[ix(1, i)]
        f[ix(2, nyp2 - i)] = -f[ix(2, i)]
    for i in range(3, nxd2p2 + 1, 2):
        h2r = c1 * (f[ix(i, nyd2p1)] + f[ix(nxp2 - i, nyd2p1)])
        h2i = c1 * (f[ix(i + 1, nyd2p1)] - f[ix(nxp3 - i, nyd2p1)])
        h1r = -c2 * (f[ix(i + 1, nyd2p1)] + f[ix(nxp3 - i, nyd2p1)])
        h1i = c2 * (f[ix(i, nyd2p1)] - f[ix(nxp2 - i, nyd2p1)])
        f[ix(i, nyd2p1)] = h1r * h2r + h1i * h2i
        f[ix(i + 1, nyd2p1)] = h1i * h2r - h2i * h1r
        f[ix(nxp2 - i, nyd2p1)] = f[ix(i, nyd2p1)]
        f[ix(nxp3 - i, nyd2p1)] = -f[ix(i + 1, nyd2p1)]
    for j in range(2, nyd2p1):
        for i in range(3, nx + 1, 2):
            h2r = c1 * (f[ix(i, j)] + f[ix(nxp2 - i, nyp2 - j)])
            h2i = c1 * (f[ix(i + 1, j)] - f[ix(nxp3 - i, nyp2 - j)])
            h1r = -c2 * (f[ix(i + 1, j)] + f[ix(nxp3 - i, nyp2 - j)])
            h1i = c2 * (f[ix(i, j)] - f[ix(nxp2 - i, nyp2 - j)])
            f[ix(i, j)] = h1r * h2r + h1i * h2i
            f[ix(i + 1, j)] = h1i * h2r - h2i * h1r
            f[ix(nxp2 - i, nyp2 - j)] = f[ix(i, j)]
            f[ix(nxp3 - i, nyp2 - j)] = -f[ix(i + 1, j)]


@jit
def _fnorm(f, ncols, nlines, nxfft):
    """rg_fnorm: both packed images to zero mean and unit sum of squares."""
    sumr = np.float32(0.0)
    sumi = np.float32(0.0)
    index = 0
    for _j in range(nlines):
        for i in range(1, ncols + 1):
            sumr = sumr + f[index + 2 * i - 2]
            sumi = sumi + f[index + 2 * i - 1]
        index = index + 2 * nxfft
    n = np.float32(ncols * nlines)
    meanr = sumr / n
    meani = sumi / n
    sumr = np.float32(0.0)
    sumi = np.float32(0.0)
    index = 0
    for _j in range(nlines):
        for i in range(1, ncols + 1):
            d = f[index + 2 * i - 2] - meanr
            sumr = sumr + d * d
            d = f[index + 2 * i - 1] - meani
            sumi = sumi + d * d
        index = index + 2 * nxfft
    sumr = np.sqrt(sumr)
    sumi = np.sqrt(sumi)
    index = 0
    for _j in range(nlines):
        for i in range(1, ncols + 1):
            f[index + 2 * i - 2] = (f[index + 2 * i - 2] - meanr) / sumr
            f[index + 2 * i - 1] = (f[index + 2 * i - 1] - meani) / sumi
        index = index + 2 * nxfft


@jit
def _fftcor_rest(f, nxfft, nyfft):
    """rg_fshift and the division by the size, between the two transforms."""
    nx = 2 * nxfft
    fac = np.float32(1.0)
    for j in range(nyfft):
        for i in range(0, nx, 2):
            f[j * nx + i] = fac * f[j * nx + i]
            f[j * nx + i + 1] = fac * f[j * nx + i + 1]
            fac = -fac
        fac = -fac
    d = np.float32(nxfft * nyfft)
    for k in range(nx * nyfft):
        f[k] = f[k] / d


def szfft(npts: int, window: int) -> int:
    nfft = npts + window // 2
    pow2 = 2
    while pow2 < nfft:
        pow2 *= 2
    return pow2


def fft_xcor(ref, image, xwindow, ywindow):
    """rg_xfget's transform part: load, normalize, correlate (rg_fftcor), and
    the window around the centre (rg_movexr)."""
    nrl, nrc = ref.shape
    nxfft = szfft(nrc, xwindow)
    nyfft = 1 if ywindow == 1 else szfft(nrl, ywindow)
    f = np.zeros(2 * nxfft * nyfft, dtype=f32)
    fv = f.reshape(nyfft, 2 * nxfft)
    fv[:nrl, 0:2 * nrc:2] = ref
    il, ic = image.shape
    fv[:il, 1:2 * ic:2] = image
    _fnorm(f, nrc, nrl, nxfft)
    ndim = 1 if nyfft == 1 else 2
    _fourn(f, nxfft, nyfft, ndim, 1)
    _mulfft(f, 2 * nxfft, nyfft)
    _fftcor_rest(f, nxfft, nyfft)
    _fourn(f, nxfft, nyfft, ndim, -1)
    ix = 1 + nxfft - 2 * (xwindow // 2)
    iy = 1 + nyfft // 2 - ywindow // 2
    xcor = np.empty((ywindow, xwindow), dtype=f32)
    for j in range(ywindow):
        start = ix - 1 + 2 * nxfft * (iy - 1 + j)
        xcor[j] = f[start:start + 2 * xwindow:2]
    return xcor


# ------------------------------------------------------------ background

def _znsum(data, lcut, hcut):
    """rg_znsum: (ngood, mean)."""
    npts = data.size
    if npts == 0:
        return 0, None
    if npts == 1:
        return 1, f32(data[0])
    s = _asum(data)
    mean = f32(s / f32(npts))
    if lcut is None and hcut is None:
        return npts, mean
    sumsq = f32(0)
    for v in data:
        sumsq = f32(sumsq + f32(v * v))
    sigma = f32(f32(sumsq / f32(npts - 1)) - f32(f32(mean * s) / f32(npts - 1)))
    sigma = f32(0) if sigma <= 0 else f32(np.sqrt(sigma))
    if sigma <= 0:
        return npts, mean
    lo = -MAX_REAL if lcut is None else f32(-lcut * sigma)
    hi = MAX_REAL if hcut is None else f32(hcut * sigma)
    ng = npts
    for v in data:
        dif = f32(v - mean)
        if lo <= dif <= hi:
            continue
        ng -= 1
        s = f32(s - v)
        sumsq = f32(sumsq - f32(v * v))
    if ng == 0:
        return 0, None
    if ng == 1:
        return 1, s
    return ng, f32(s / f32(ng))


def _amed(a) -> f32:
    """amedr: the first for one or two points, else the (n+1)/2-th smallest."""
    n = a.size
    if n in (1, 2):
        return f32(a[0])
    if n == 3:
        a1, a2, a3 = a[0], a[1], a[2]
        if a1 < a2:
            return f32(a2 if a2 < a3 else (a3 if a1 < a3 else a1))
        return f32(a2 if a2 > a3 else (a1 if a1 < a3 else a3))
    return f32(np.sort(a)[(n + 1) // 2 - 1])


def _awvg_sigma(a):
    """aavgr (awvgr without cuts): mean and sigma, accumulated in double as
    awvg does for reals."""
    s = 0.0
    s2 = 0.0
    for v in a:
        v = float(v)
        s += v
        s2 += v * v
    n = a.size
    mean = s / n
    if n == 1:
        return f32(mean), f32(INDEFR)
    var = (s2 - mean * s) / (n - 1)
    return f32(mean), (f32(0) if var <= 0 else f32(math.sqrt(var)))


def _znmedian(data, lcut, hcut):
    """rg_znmedian: (ngood, median)."""
    npts = data.size
    if lcut is None and hcut is None:
        return npts, _amed(data)
    sd = np.sort(data)
    if npts % 2 == 0:
        median = f32(f32(sd[(1 + npts) // 2 - 1] + sd[(1 + npts) // 2]) / f32(2))
    else:
        median = f32(sd[(1 + npts) // 2 - 1])
    _, sigma = _awvg_sigma(sd)
    if sigma <= 0:
        return npts, median
    with np.errstate(over="ignore"):
        lo = f32(-(lcut if lcut is not None else INDEFR) * sigma)
        hi = f32((hcut if hcut is not None else INDEFR) * sigma)
    lindex = hindex = 1
    for i in range(1, npts + 1):
        lindex = i
        if f32(sd[i - 1] - median) >= lo:
            break
    for i in range(npts, 0, -1):
        hindex = i
        if f32(sd[i - 1] - median) <= hi:
            break
    ng = hindex - lindex + 1
    if ng <= 0:
        return ng, None
    b = lindex - 1
    if ng % 2 == 0:
        return ng, f32(f32(sd[b + (ng + 1) // 2 - 1] + sd[b + (ng + 1) // 2]) / f32(2))
    return ng, f32(sd[b + (ng + 1) // 2 - 1])


def _gsrej(sf, x, y, z, w) -> None:
    """gsrej (real): one point's terms taken out of the normal equations."""
    dt = sf.dt
    sf.npts -= 1
    xb = gs._bases_one(sf.type, x, sf.xorder, sf.xmaxmin, sf.xrange, dt)
    yb = gs._bases_one(sf.type, y, sf.yorder, sf.ymaxmin, sf.yrange, dt)
    z, w = dt(z), dt(w)
    maxorder = max(sf.xorder + 1, sf.yorder + 1)
    xorder = sf.xorder
    ntimes = 0
    vz = 0
    row = 0
    for ly in range(1, sf.yorder + 1):
        byw = dt(w * yb[ly - 1])
        for k in range(1, xorder + 1):
            bw = dt(byw * xb[k - 1])
            sf.vector[vz + k - 1] = dt(sf.vector[vz + k - 1] - dt(bw * z))
            ii, xindex, yindex, xxorder = 0, k, ly, xorder
            for _j in range(k + ntimes, sf.ncoeff + 1):
                sf.matrix[row, ii] = dt(sf.matrix[row, ii]
                                        - dt(dt(bw * xb[xindex - 1]) * yb[yindex - 1]))
                if xindex % xxorder == 0:
                    xindex = 1
                    yindex += 1
                    if sf.xterms == gs.XNONE:
                        xxorder = 1
                    elif sf.xterms == gs.XHALF and yindex + sf.xorder > maxorder:
                        xxorder -= 1
                else:
                    xindex += 1
                ii += 1
            row += 1
        vz += xorder
        ntimes += xorder
        if sf.xterms == gs.XNONE:
            xorder = 1
        elif sf.xterms == gs.XHALF and ly + sf.xorder + 1 > maxorder:
            xorder -= 1


def _border_rows(data, nx, ny, wx, wy, full):
    """The (x indices, y, data) pieces rg_gsaccum / rg_gsborder (and the sigma and
    reject loops beside them) walk, data flat; x indices 0-based."""
    pieces = []
    if full:
        for i in range(1, ny + 1):
            pieces.append((0, nx, i, (i - 1) * nx))
        return pieces
    nborder = nx * ny - (nx - wx) * (ny - wy)     # sic: not the border's size
    index = 0
    for i in range(1, wy + 1):
        pieces.append((0, nx, i, index))
        index += nx
    index = nx * wy
    for i in range(wy + 1, ny - wy + 1):
        pieces.append((0, wx, i, index))
        index += wx
        pieces.append((nx - wx, wx, i, index, 0))
        index += wx
    index = nborder - nx * wy
    for i in range(ny - wy + 1, ny + 1):
        pieces.append((0, nx, i, index))
        index += nx
    return pieces


def _slope(data, nx, ny, border, loreject, hireject, wyborder=None):
    """rg_slope: a plane fitted to the data or its border, one rejection pass.
    The coefficients (zero, x slope, y slope) or None for ERR. `border` is the
    border's width in x, and in y too unless `wyborder` is given (psfmatch)."""
    sf = gs.init(gs.POLYNOMIAL, 2, 2, gs.XNONE, 1.0, float(nx), 1.0, float(ny), real=True)
    x = np.arange(1, nx + 1, dtype=f32)
    full = data.size >= nx * ny
    wb = 0 if border is None else border
    pieces = _border_rows(data, nx, ny, wb, wb if wyborder is None else wyborder, full)
    gs.zero(sf)
    for x0, n, yv, index, *_ in pieces:
        if n > 0:
            gs.accumulate(sf, x[x0:x0 + n], np.full(n, f32(yv)), data[index:index + n],
                          np.ones(n, dtype=f32))
    if gs.solve(sf) == gs.NO_DEG_FREEDOM:
        return None
    if loreject is not None or hireject is not None:
        total = f32(0)
        npts = 0
        for x0, n, yv, index, *_ in pieces:
            if n <= 0:
                continue
            zfit = np.asarray(data[index:index + n], dtype=f32) - \
                np.asarray(gs.vector(sf, x[x0:x0 + n], np.full(n, f32(yv), dtype=f32)),
                           dtype=f32)
            for v in zfit:
                total = f32(total + f32(v * v))
                npts += 1
        sigma = f32(np.sqrt(f32(total / f32(npts))))
        if sigma <= 0:
            return [f32(c) for c in sf.coeff[:3]]
        lcut = f32(-loreject * sigma) if loreject is not None else -MAX_REAL
        hcut = f32(hireject * sigma) if hireject is not None else MAX_REAL
        for x0, n, yv, index, *rx in pieces:
            if n <= 0:
                continue
            zfit = np.asarray(data[index:index + n], dtype=f32) - \
                np.asarray(gs.vector(sf, x[x0:x0 + n], np.full(n, f32(yv), dtype=f32)),
                           dtype=f32)
            # sic: rg_breject takes the right side's points out at the left
            # side's x (gsrej (gs, x[j], ...)).
            xr = rx[0] if rx else x0
            for jj in range(n):
                if zfit[jj] < lcut or zfit[jj] > hcut:
                    _gsrej(sf, x[xr + jj], f32(yv), data[index + jj], f32(1))
        if gs.solve(sf) == gs.NO_DEG_FREEDOM:
            return None
    return [f32(c) for c in sf.coeff[:3]]


def _border(buf, border):
    """rg_border: the pixels within `border` of the edges, row by row."""
    ny, nx = buf.shape
    pnx = max(0, nx - 2 * border)
    pny = max(0, ny - 2 * border)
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
    return np.concatenate(parts).astype(f32)


def xscale(xc: XC, data, nx: int, ny: int, offset=f32(0)):
    """rg_xscale: the background's (zero, x slope, y slope)."""
    if xc.background == "mean":
        n, zero = _znsum(data, xc.loreject, xc.hireject)
        return [f32(0) if n <= 0 else zero, f32(0), f32(0)]
    if xc.background == "median":
        n, zero = _znmedian(data, xc.loreject, xc.hireject)
        return [f32(0) if n <= 0 else zero, f32(0), f32(0)]
    if xc.background == "plane":
        c = _slope(data, nx, ny, xc.border, xc.loreject, xc.hireject)
        return [f32(0)] * 3 if c is None else c
    return [f32(offset), f32(0), f32(0)]


def _background(xc: XC, buf):
    ny, nx = buf.shape
    if xc.border is None:
        return xscale(xc, buf.ravel(), nx, ny)
    return xscale(xc, _border(buf, xc.border), nx, ny)


# ------------------------------------------------------------ the regions

class Image:
    """What rg_ximget reads from: the pixels in real, with IRAF's boundary
    (nearest, as wide as the image) for the input image."""

    def __init__(self, data, extend: bool):
        data = np.asarray(data, dtype=f32)
        self.ndim = data.ndim
        self.data = data.reshape(1, -1) if data.ndim == 1 else data
        self.nlines, self.ncols = self.data.shape
        self.pad = max(self.ncols, self.nlines) if extend else 0
        self.ext = np.pad(self.data, self.pad, mode="edge") if extend else self.data

    def get(self, c1, c2, l1, l2):
        p = self.pad
        if self.ndim == 1:
            l1 = l2 = 1
        if (c1 < 1 - p or c2 > self.ncols + p or l1 < 1 - p or l2 > self.nlines + p):
            raise XregisterError("Pixel subscript out of bounds")
        return self.ext[l1 - 1 + p:l2 + p, c1 - 1 + p:c2 + p].copy()


def _lags(xc: XC, rc1, rc2, rl1, rl2, ywindow):
    if xc.nrefpts > 0:
        xm, ym = f32(f32(rc1 + rc2) / f32(2)), f32(f32(rl1 + rl2) / f32(2))
        rx, ry = etransform(xc, xm, ym)
        xlag = int(f32(rx - xm))
        ylag = 0 if ywindow == 1 else int(f32(ry - ym))
    else:
        xlag = xc.xlag
        ylag = 0 if ywindow == 1 else xc.ylag
    return xlag, ylag


def xcget(xc: XC, imr: Image, im1: Image, i: int):
    """rg_xcget and rg_xfget: the correlation function of region i, or None."""
    reg = xc.regions[i - 1]
    nrimcols, nrimlines = imr.ncols, (1 if imr.ndim == 1 else imr.nlines)
    nimcols, nimlines = im1.ncols, (1 if im1.ndim == 1 else im1.nlines)
    rc1 = max(1, min(nrimcols, reg.rc1))
    rc2 = min(nrimcols, max(1, reg.rc2))
    rl1 = max(1, min(nrimlines, reg.rl1))
    rl2 = min(nrimlines, max(1, reg.rl2))
    nrcols = rc2 - rc1 + 1
    nrlines = rl2 - rl1 + 1
    if rc1 > nrimcols or rc2 < 1 or rl1 > nrimlines or rl2 < 1:
        xc.stderr.append(f"Reference section: {xc.refimage}[{rc1}:{rc2},{rl1}:{rl2}] "
                         "is off image.")
        return None
    xwindow = xc.xwindow
    ywindow = 1 if nrlines == 1 else xc.ywindow
    fourier = xc.cfunc == "fourier"
    # sic: rg_xfget tests the input image's dimension here, rg_xcget the reference's
    ndim = im1.ndim if fourier else imr.ndim
    if nrcols < xwindow or (ndim == 2 and nrlines < ywindow):
        xc.stderr.append(f"Reference section: {xc.refimage}[{rc1}:{rc2},{rl1}:{rl2}] "
                         "has too few points.")
        return None
    xlag, ylag = _lags(xc, rc1, rc2, rl1, rl2, ywindow)
    if fourier:
        c1, c2, l1, l2 = rc1 + xlag, rc2 + xlag, rl1 + ylag, rl2 + ylag
    else:
        c1 = rc1 + xlag - xwindow // 2
        c2 = rc2 + xlag + xwindow // 2
        l1 = rl1 + ylag - ywindow // 2
        l2 = rl2 + ylag + ywindow // 2
    ncols = c2 - c1 + 1
    nlines = l2 - l1 + 1
    if c1 > nimcols or c2 < 1 or l1 > nimlines or l2 < 1:
        xc.stderr.append(f"Image section: {xc.image}[{c1}:{c2},{l1}:{l2}] is off image.")
        return None
    if ncols < xwindow or (im1.ndim == 2 and nlines < ywindow):
        xc.stderr.append(f"Image section: {xc.image}[{c1}:{c2},{l1}:{l2}] "
                         "has too few points.")
        return None
    rbuf = imr.get(rc1, rc2, rl1, rl2)
    if reg.rzero is None or reg.rxslope is None or reg.ryslope is None:
        reg.rzero, reg.rxslope, reg.ryslope = _background(xc, rbuf)
    _subtract(rbuf, f32(reg.rzero), f32(reg.rxslope), f32(reg.ryslope))
    ibuf = im1.get(c1, c2, l1, l2)
    co = _background(xc, ibuf)
    _subtract(ibuf, f32(co[0]), f32(co[1]), f32(co[2]))
    if xc.apodize > 0:
        _apodize(rbuf, xc.apodize)
        _apodize(ibuf, xc.apodize)
    if xc.filter == "laplace":
        rbuf = _laplace(rbuf)
        ibuf = _laplace(ibuf)
    if fourier:
        return fft_xcor(rbuf, ibuf, xwindow, ywindow)
    if xc.cfunc == "discrete":
        return _xconv(rbuf, ibuf, xwindow, ywindow)
    return _xdiff(rbuf, ibuf, xwindow, ywindow)


# ------------------------------------------------------------ the peak

def _alim2(xcor):
    """rg_alim2r: the first maximum, 1-based (i, j)."""
    datamax = -MAX_REAL
    bi = bj = 1
    ny, nx = xcor.shape
    for jj in range(ny):
        for ii in range(nx):
            if xcor[jj, ii] > datamax:
                datamax = xcor[jj, ii]
                bi, bj = ii + 1, jj + 1
    return bi, bj


def _marginals(xcor, xlo, xhi, ylo, yhi):
    nx, ny = xhi - xlo + 1, yhi - ylo + 1
    xm = np.zeros(nx, dtype=f32)
    for i in range(xlo, xhi + 1):
        s = f32(0)
        for j in range(ylo, yhi + 1):
            s = f32(s + xcor[j - 1, i - 1])
        xm[i - xlo] = s
    xm = (xm / f32(ny)).astype(f32)
    ym = np.zeros(ny, dtype=f32)
    for j in range(ylo, yhi + 1):
        s = f32(0)
        for i in range(xlo, xhi + 1):
            s = f32(s + xcor[j - 1, i - 1])
        ym[j - ylo] = s
    ym = (ym / f32(nx)).astype(f32)
    return xm, ym


def _centroid(a) -> f32:
    """rg_centroid: the mean-subtracted, positive part's first moment."""
    npts = a.size
    mean = f32(_asum(a) / f32(npts))
    sumi = f32(0)
    sumix = f32(0)
    for i in range(1, npts + 1):
        dif = f32(a[i - 1] - mean)
        if dif < 0:
            continue
        sumi = f32(sumi + dif)
        sumix = f32(sumix + f32(f32(i) * dif))
    if gs_fp_equalr(sumi, f32(0)):
        return f32(f32(f32(1) + f32(npts)) / f32(2))
    return f32(sumix / sumi)


def _offset(s, lo, window):
    """shift + lo - 1 - (1.0 + window) / 2.0, in real."""
    return f32(f32(f32(s + f32(lo)) - f32(1)) - f32(f32(f32(1) + f32(window)) / f32(2)))


def _imean(xcor, xwindow, ywindow, xcbox, ycbox):
    xi, yi = _alim2(xcor)
    xlo, xhi = max(1, xi - xcbox // 2), min(xwindow, xi + xcbox // 2)
    ylo, yhi = max(1, yi - ycbox // 2), min(ywindow, yi + ycbox // 2)
    xm, ym = _marginals(xcor, xlo, xhi, ylo, yhi)
    return _offset(_centroid(xm), xlo, xwindow), _offset(_centroid(ym), ylo, ywindow)


def _iparab(x, y):
    """rg_iparab: the parabola through three points."""
    x1, x2, x3 = f32(x[0]), f32(x[1]), f32(x[2])
    y1, y2, y3 = f32(y[0]), f32(y[1]), f32(y[2])
    c3 = f32(f32(f32(f32(y1 - y2) * f32(x2 - x3)) / f32(x1 - x2)) - f32(y2 - y3))
    c3 = f32(c3 / f32(f32(f32(f32(f32(x1 * x1) - f32(x2 * x2)) * f32(x2 - x3))
                          / f32(x1 - x2)) - f32(f32(x2 * x2) - f32(x3 * x3))))
    c2 = f32(f32(y1 - y2) - f32(c3 * f32(f32(x1 * x1) - f32(x2 * x2))))
    c2 = f32(c2 / f32(x1 - x2))
    c1 = f32(f32(y1 - f32(c2 * x1)) - f32(c3 * f32(x1 * x1)))
    return c1, c2, c3


def _vertex(c):
    with np.errstate(divide="ignore", invalid="ignore"):
        return f32(-c[1] / f32(f32(2) * c[2]))


def _iparabolic(xcor, xwindow, ywindow):
    xi, yi = _alim2(xcor)
    xlo, xhi = max(1, xi - 1), min(xwindow, xi + 1)
    ylo, yhi = max(1, yi - 1), min(ywindow, yi + 1)
    nx, ny = xhi - xlo + 1, yhi - ylo + 1
    x = [f32(1), f32(2), f32(3)]
    xfit = [f32(0)] * 3
    yfit = [f32(0)] * 3
    c = (f32(0), f32(0), f32(0))
    if nx >= 3:
        for j in range(ylo, yhi + 1):
            y = [xcor[j - 1, i - 1] for i in range(xlo, xhi + 1)]
            c = _iparab(x, y)
            xf = _vertex(c)
            xfit[j - ylo] = xf
            yfit[j - ylo] = f32(f32(c[0] + f32(c[1] * xf)) + f32(c[2] * f32(xf * xf)))
        if ny >= 3:
            c = _iparab(xfit, yfit)
        xshift = _vertex(c)
    else:
        xshift = f32(xi - xlo + 1)
    if ny >= 3:
        for i in range(xlo, xhi + 1):
            y = [xcor[j - 1, i - 1] for j in range(ylo, yhi + 1)]
            c = _iparab(x, y)
            xf = _vertex(c)
            xfit[i - xlo] = xf
            yfit[i - xlo] = f32(f32(c[0] + f32(c[1] * xf)) + f32(c[2] * f32(xf * xf)))
        c = _iparab(xfit, yfit)
        yshift = _vertex(c)
    else:
        yshift = f32(yi - ylo + 1)
    return _offset(xshift, xlo, xwindow), _offset(yshift, ylo, ywindow)


# rg_xcenter and arbpix for the sawtooth

def _xcenter(x, data, width):
    """rg_xcenter: the triangle (sawtooth) centring of the older center1d.
    (xc, ic) or (None, None)."""
    npts = data.size
    x = f32(x)
    i = int(f32(x + f32(0.5)))
    while i < npts and data[i - 1] <= data[i]:
        i += 1
    j = int(f32(x + f32(0.5)))
    while j > 1 and data[j - 1] <= data[j - 2]:
        j -= 1
    xc = f32(i) if f32(f32(i) - x) < f32(x - f32(j)) else f32(j)
    hwidth = f32(width / f32(2))
    if xc - hwidth < 1 or xc + hwidth > npts:
        return None, None
    a1 = Interpolant("spline3", data)
    a2 = Interpolant("spline3", (data * np.arange(1, npts + 1, dtype=f32)).astype(f32))
    dxlast = f32(1)
    dxcheck = 0
    half = f32(hwidth / f32(2))
    ic = None
    for _ in range(100):
        a, b = f32(xc - hwidth), f32(xc - half)
        g1, g2 = f32(a1.integral(a, b)), f32(a2.integral(a, b))
        sum1 = f32(f32(f32(xc - hwidth) * g1) - g2)
        sum2 = f32(-g1)
        a, b = b, f32(xc + half)
        g1, g2 = f32(a1.integral(a, b)), f32(a2.integral(a, b))
        sum1 = f32(f32(sum1 - f32(xc * g1)) + g2)
        sum2 = f32(sum2 + g1)
        a, b = b, f32(xc + hwidth)
        g1, g2 = f32(a1.integral(a, b)), f32(a2.integral(a, b))
        sum1 = f32(f32(sum1 + f32(f32(xc + hwidth) * g1)) - g2)
        sum2 = f32(sum2 - g1)
        if sum2 == 0:
            break
        dx = max(f32(-1), min(f32(1), f32(sum1 / abs(sum2))))
        dxabs = abs(dx)
        xc = f32(xc + dx)
        ic = f32(a1(xc))
        if xc - hwidth < 1 or xc + hwidth > npts:
            break
        if dxabs < f32(0.001):
            return xc, ic
        if dxabs > f32(dxlast + f32(0.005)):
            dxcheck += 1
            if dxcheck > 3:
                break
        else:
            dxcheck = 0
            dxlast = dxabs
    return None, None


def _x1dcenter(x, data, width, radius):
    """rg_x1dcenter for an emission feature, threshold 0."""
    npts = data.size
    if x is None or x < 1 or x > npts:
        return None, None
    x = f32(x)
    wid = max(f32(width), f32(3))
    rad = max(f32(2), f32(radius))
    x1 = int(max(f32(1), f32(f32(f32(x - f32(wid / f32(2))) - rad) - wid)))
    x2 = int(min(f32(npts), f32(f32(f32(f32(x + f32(wid / f32(2))) + rad) + wid) + f32(1))))
    seg = data[x1 - 1:x2]
    a, b = seg[0], seg[0]
    for v in seg:
        if v < a:
            a = v
        elif v > b:
            b = v
    if f32(b - a) < 0:
        return None, None
    x1 = int(max(f32(1), f32(f32(x - f32(wid / f32(2))) - rad)))
    x2 = int(min(f32(npts), f32(f32(f32(x + f32(wid / f32(2))) + rad) + f32(1))))
    work = np.maximum(data[x1 - 1:x2] - f32(0), f32(0)).astype(f32)
    xc, ic = _xcenter(f32(f32(x - f32(x1)) + f32(1)), work, wid)
    if xc is not None:
        xc = f32(f32(xc + f32(x1)) - f32(1))
        if abs(f32(x - xc)) > radius:
            return None, None
    return xc, ic


def _cbsp(tau, y):
    """iicbsp with both second derivatives zero (ibcbeg = ibcend = 2)."""
    n = len(tau)
    c = np.zeros((4, n), dtype=f32)
    c[0] = y
    for m in range(1, n):
        c[2, m] = f32(tau[m] - tau[m - 1])
        c[3, m] = f32(f32(c[0, m] - c[0, m - 1]) / c[2, m])
    c[3, 0] = f32(2)
    c[2, 0] = f32(1)
    c[1, 0] = f32(f32(f32(3) * c[3, 1]) - f32(f32(c[2, 1] / f32(2)) * c[1, 0]))
    if n > 2:
        for m in range(1, n - 1):
            g = f32(-c[2, m + 1] / c[3, m - 1])
            c[1, m] = f32(f32(g * c[1, m - 1]) + f32(f32(3) * f32(f32(c[2, m] * c[3, m + 1])
                                                               + f32(c[2, m + 1] * c[3, m]))))
            c[3, m] = f32(f32(g * c[2, m - 1]) + f32(f32(2) * f32(c[2, m] + c[2, m + 1])))
    c[1, n - 1] = f32(f32(f32(3) * c[3, n - 1]) + f32(f32(c[2, n - 1] / f32(2)) * c[1, n - 1]))
    c[3, n - 1] = f32(2)
    g = f32(f32(-1) / c[3, n - 2])
    c[3, n - 1] = f32(f32(g * c[2, n - 2]) + c[3, n - 1])
    c[1, n - 1] = f32(f32(f32(g * c[1, n - 2]) + c[1, n - 1]) / c[3, n - 1])
    for j in range(n - 2, -1, -1):
        c[1, j] = f32(f32(c[1, j] - f32(c[2, j] * c[1, j + 1])) / c[3, j])
    for i in range(1, n):
        dtau = c[2, i]
        divdf1 = f32(f32(c[0, i] - c[0, i - 1]) / dtau)
        divdf3 = f32(f32(c[1, i - 1] + c[1, i]) - f32(f32(2) * divdf1))
        c[2, i - 1] = f32(f32(f32(2) * f32(f32(divdf1 - c[1, i - 1]) - divdf3)) / dtau)
        c[3, i - 1] = f32(f32(divdf3 / dtau) * f32(f32(6) / dtau))
    return c


class _Badpix:
    """ii_badpix's locals, which IRAF leaves as they were when the pixel before
    the bad one is bad too."""

    def __init__(self):
        self.tx: list = []
        self.td: list = []
        self.pdown = 0


def _arbpix_spline3(datain):
    """arbpix with spline3: INDEF (None) values interpolated."""
    n = len(datain)
    bad = [v is None for v in datain]
    if all(bad):
        return [None] * n
    if not any(bad):
        return list(datain)
    ka = bad.index(False)
    kb = n - 1 - bad[::-1].index(False)
    out = list(datain)
    for k in range(ka):
        out[k] = datain[ka]
    for k in range(n - 1, kb, -1):
        out[k] = datain[kb]
    seg = datain[ka:kb + 1]
    st = _Badpix()
    for k in range(ka, kb + 1):
        if datain[k] is None:
            out[k] = _badpix(seg, k - ka + 1, st)
    return out


def _badpix(d, index, st):
    npix = len(d)
    if d[index - 2] is not None:
        ngood = 8
        pdown = 0
        j = index - 1
        while j >= 1 and pdown < ngood:
            if d[j - 1] is not None:
                pdown += 1
            j -= 1
        tx, td = [], []
        for jj in range(j + 1, index):
            if d[jj - 1] is not None:
                td.append(f32(d[jj - 1]))
                tx.append(f32(jj))
        pup = 0
        j = index + 1
        while j <= npix and pup < ngood:
            if d[j - 1] is not None:
                pup += 1
                td.append(f32(d[j - 1]))
                tx.append(f32(j))
            j += 1
        st.tx, st.td, st.pdown = tx, td, pdown
    c = _cbsp(st.tx, st.td)
    h = f32(f32(index) - st.tx[st.pdown - 1])
    p = st.pdown - 1
    # cc1 + h * (cc2 + h * (cc3 + h * cc4 / 3.) / 2.)
    t3 = f32(c[2, p] + f32(f32(h * c[3, p]) / f32(3)))
    t2 = f32(c[1, p] + f32(f32(h * t3) / f32(2)))
    return f32(c[0, p] + f32(h * t2))


def _sawtooth(xcor, xwindow, ywindow, xcbox, ycbox):
    xi, yi = _alim2(xcor)
    xlo, xhi = max(1, xi - xcbox), min(xwindow, xi + xcbox)
    ylo, yhi = max(1, yi - ycbox), min(ywindow, yi + ycbox)
    nx, ny = xhi - xlo + 1, yhi - ylo + 1
    wx, wy = f32(f32(nx) / f32(2)), f32(f32(ny) / f32(2))
    if ny >= 3:
        yfit = []
        for j in range(ylo, yhi + 1):
            row = np.array([xcor[j - 1, i - 1] for i in range(xlo, xhi + 1)], dtype=f32)
            yfit.append(_x1dcenter(f32(xi - xlo + 1), row, wx, wx)[1])
        clean = _arbpix_spline3(yfit)
        if any(v is None for v in clean):
            clean = [INDEFR if v is None else v for v in clean]
        yshift = _x1dcenter(f32(yi - ylo + 1), np.array(clean, dtype=f32), wy, wy)[0]
        if yshift is None:
            yshift = f32(yi - ylo + 1)
    else:
        yshift = f32(yi - ylo + 1)
    yshift = _offset(yshift, ylo, ywindow)
    if nx >= 3:
        if ny >= 3:
            yfit = []
            for i in range(xlo, xhi + 1):
                col = np.array([xcor[j - 1, i - 1] for j in range(ylo, yhi + 1)], dtype=f32)
                yfit.append(_x1dcenter(f32(yi - ylo + 1), col, wy, wy)[1])
            clean = _arbpix_spline3(yfit)
            if any(v is None for v in clean):
                clean = [INDEFR if v is None else v for v in clean]
            xshift = _x1dcenter(f32(xi - xlo + 1), np.array(clean, dtype=f32), wx, wx)[0]
        else:
            xshift = _x1dcenter(f32(xi - xlo + 1), np.asarray(xcor[0, xlo - 1:xhi], f32),
                                wx, wx)[0]
        if xshift is None:
            xshift = f32(xi - xlo + 1)
    else:
        xshift = f32(xi - xlo + 1)
    return _offset(xshift, xlo, xwindow), yshift


def fit_peak(xc: XC, xcor, i: int):
    """rg_fit: the peak, and the region's shift."""
    reg = xc.regions[i - 1]
    nrlines = reg.rl2 - reg.rl1 + 1
    xwindow = xc.xwindow
    ywindow = 1 if nrlines == 1 else xc.ywindow
    xcbox = xc.xcbox
    ycbox = 1 if nrlines == 1 else xc.ycbox
    if xc.pfunc == "none":
        xi, yi = _alim2(xcor)
        xs = f32(f32(xi) - f32(f32(f32(1) + f32(xwindow)) / f32(2)))
        ys = f32(f32(yi) - f32(f32(f32(1) + f32(ywindow)) / f32(2)))
    elif xc.pfunc == "sawtooth":
        xs, ys = _sawtooth(xcor, xwindow, ywindow, xcbox, ycbox)
    elif xc.pfunc == "parabola":
        xs, ys = _iparabolic(xcor, xwindow, ywindow)
    else:
        xs, ys = _imean(xcor, xwindow, ywindow, xcbox, ycbox)
    if xc.nrefpts > 0:
        xin = f32(f32(reg.rc1 + reg.rc2) / f32(2))
        yin = f32(f32(reg.rl1 + reg.rl2) / f32(2))
        xo, yo = etransform(xc, xin, yin)
        xlag, ylag = int(f32(xo - xin)), int(f32(yo - yin))
    else:
        xlag, ylag = xc.xlag, xc.ylag
    xs = f32(-f32(xs + f32(xlag)))
    ys = f32(-f32(ys + f32(ylag)))
    reg.xshift, reg.yshift = xs, ys
    return xs, ys


def cross(xc: XC, imr: Image, im1: Image):
    """rg_cross: every region; the average of the good ones."""
    xav, yav = f32(0), f32(0)
    ngood = 0
    for i in range(1, len(xc.regions) + 1):
        xcor = xcget(xc, imr, im1, i)
        if xcor is None:
            xc.regions[i - 1].xshift = xc.regions[i - 1].yshift = None
            continue
        xs, ys = fit_peak(xc, xcor, i)
        xav = f32(xav + xs)
        yav = f32(yav + ys)
        ngood += 1
    if ngood > 0:
        xav = f32(xav / f32(ngood))
        yav = f32(yav / f32(ngood))
    return xav, yav


# ------------------------------------------------------------ the database

def _g(v) -> str:
    return "INDEF" if v is None else iraffmt.g(float(v))


def db_params(xc: XC) -> str:
    """rg_xdbparams."""
    return (f"\n# {iraffmt.cnvtime()}\nbegin\t{xc.record}\n\tinput\t\t{xc.image}\n"
            f"\treference\t{xc.refimage}\n\tnregions\t{len(xc.regions)}\n")


def db_regions(xc: XC) -> str:
    """rg_xwreg."""
    out = []
    for reg in xc.regions:
        xin = f32(f32(reg.rc1 + reg.rc2) / f32(2))
        yin = f32(f32(reg.rl1 + reg.rl2) / f32(2))
        if xc.nrefpts > 0:
            xo, yo = etransform(xc, xin, yin)
            xlag, ylag = int(f32(xo - xin)), int(f32(yo - yin))
        else:
            xlag, ylag = xc.xlag, xc.ylag
        out.append(f"\t[{reg.rc1}:{reg.rc2},{reg.rl1}:{reg.rl2}]\t"
                   f"[{reg.rc1 + xlag}:{reg.rc2 + xlag},{reg.rl1 + ylag}:{reg.rl2 + ylag}]"
                   f"\t{_g(reg.xshift if reg.yshift is not None else None)}"
                   f"\t{_g(reg.yshift if reg.xshift is not None else None)}\n")
    return "".join(out)


def db_shift(xc: XC) -> str:
    return f"\txshift\t\t{_g(xc.txshift)}\n\tyshift\t\t{_g(xc.tyshift)}\n"


def correlate(xc: XC, imr: Image, im1: Image, dformat: bool) -> str:
    """rg_xcorr for the correlating functions: the shifts, the text written to
    the shifts file, and the next lag."""
    head = db_params(xc) if dformat else ""
    xs, ys = cross(xc, imr, im1)
    xc.txshift, xc.tyshift = xs, ys
    if dformat:
        text = head + db_regions(xc) + db_shift(xc)
    else:
        text = f"{xc.image}  {_g(xs)}  {_g(ys)}\n"
    if xc.nrefpts > 0:
        xc.xlag = xc.ylag = 0
    elif xc.dxlag is None or xc.dylag is None:
        xc.xlag, xc.ylag = _nint(-xs), _nint(-ys)
    else:
        xc.xlag += xc.dxlag
        xc.ylag += xc.dylag
    return text


def _nint(v) -> int:
    v = float(v)
    return int(math.floor(v + 0.5)) if v >= 0 else -int(math.floor(-v + 0.5))


# ------------------------------------------------------------ the overlap

class Overlap:
    """rg_overlap / rg_poverlap."""

    def __init__(self):
        self.x1 = self.x2 = self.y1 = self.y2 = None
        self.ncols = self.nlines = None

    def add(self, ncols: int, nlines: int, xshift, yshift):
        xlo = f32(f32(1) + f32(xshift))
        xhi = f32(f32(ncols) + f32(xshift))
        ylo = f32(f32(1) + f32(yshift))
        yhi = f32(f32(nlines) + f32(yshift))
        ixlo = int(xlo)
        if xlo > ixlo:
            ixlo += 1
        ixhi = int(xhi)
        if xhi < ixhi:
            ixhi -= 1
        iylo = int(ylo)
        if ylo > iylo:
            iylo += 1
        iyhi = int(yhi)
        if yhi < iyhi:
            iyhi -= 1
        self.x1 = ixlo if self.x1 is None else max(ixlo, self.x1)
        self.x2 = ixhi if self.x2 is None else min(ixhi, self.x2)
        self.y1 = iylo if self.y1 is None else max(iylo, self.y1)
        self.y2 = iyhi if self.y2 is None else min(iyhi, self.y2)
        self.ncols = ncols if self.ncols is None else min(self.ncols, ncols)
        self.nlines = nlines if self.nlines is None else min(self.nlines, nlines)

    def lines(self) -> list[str]:
        def s(v):
            return "INDEF" if v is None else str(v)

        out = [f"Overlap region: [{s(self.x1)}:{s(self.x2)},{s(self.y1)}:{s(self.y2)}]"]
        if self.x1 is None:
            return out
        vx1 = max(1, min(self.x1, self.ncols))
        vx2 = max(1, min(self.x2, self.ncols))
        vy1 = max(1, min(self.y1, self.nlines))
        vy2 = max(1, min(self.y2, self.nlines))
        if (vx1, vx2, vy1, vy2) != (self.x1, self.x2, self.y1, self.y2):
            out.append(f"Vignetted overlap region: [{vx1}:{vx2},{vy1}:{vy2}]")
        return out


# ------------------------------------------------------------ the shift

def shift_image(data, xshift, yshift, interp: str, boundary: str, constant: float):
    """rg_xshiftim: imshift's two paths, with xregister's test for a whole
    shift (sic: the y shift compared with the integer part of the x shift)."""
    from . import imshift as S

    xs, ys = f32(xshift), f32(yshift)
    kind = S.parse_interp(interp)[0]
    data = np.asarray(data, dtype=f32)
    two = data.reshape(1, -1) if data.ndim == 1 else data
    if kind == "nearest":
        out = S._integer(two, S._nint(float(xs)), S._nint(float(ys)), boundary, constant)
    elif gs_fp_equalr(xs, f32(int(xs))) and gs_fp_equalr(ys, f32(int(xs))):
        out = S._integer(two, int(xs), int(ys), boundary, constant)
    else:
        out = S._fractional(two, float(xs), float(ys), interp, boundary, constant,
                            single=True)
    return out.reshape(data.shape)


def shift_wcs(header, xshift, yshift) -> None:
    """mw_openim, mw_shift (both axes), mw_saveim."""
    from . import imwcs

    mw = imwcs.loadim(header)
    shifts = [float(f32(xshift)), float(f32(yshift))]
    for k in range(min(mw.ndim, 2)):
        mw.ltv[k] = shifts[k] + mw.ltv[k]
    imwcs.saveim(mw, header)
