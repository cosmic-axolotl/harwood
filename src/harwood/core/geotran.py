"""IRAF's geotran (images.immatch), ported: an image resampled through the
transformation geomap fitted.

From iraf-community 2.18, pkg/images/immatch/src/geometry: t_geotran.x (the
output geometry and the database record), geotimtran.x and geotran.x (the
resampling), geofunc.gx (rotation, scale and shift put into a surface).

What IRAF does, and so what this does:

- the record's coefficients are read as reals (gargr), so everything is single
  precision, whatever calctype geomap used;
- the output grid runs from the record's xmin, xmax, ymin, ymax -- geomap's
  limits, the reference list's own range unless they were given -- in steps of
  xscale and yscale, one pixel by default, so the output's size is that range
  plus one, not the input's;
- each output pixel is the input interpolated where the surfaces send it, on a
  buffer read from the input extended past its edges by the boundary rule, a
  margin of 3 pixels around what the block needs (16 for spline3, the half
  width for sinc); the output is done in blocks of nxblock by nyblock, and
  spline3, fitted on each block's buffer, depends on them as IRAF's does;
- fluxconserve multiplies by the pixel area: the Jacobian at the centre of the
  surface for a linear transformation, pixel by pixel for a distortion.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import gsurfit as gs

f32 = np.float32
RADIAN = f32(57.295779513082320877)
MAX_REAL = f32(3.402823e38)
NMARGIN = 3
NMARGIN_SPLINE3 = 16
MODES = ("linear", "distortion", "geometric")


class GeotranError(ValueError):
    """What stops geotran, in IRAF's words."""


@dataclass
class Geo:
    """GT_* of geotran.h; None is INDEF."""

    geomode: str | None = "geometric"      #: None: no database (GT_NONE)
    ncols: int | None = None
    nlines: int | None = None
    xmin: float | None = None
    xmax: float | None = None
    ymin: float | None = None
    ymax: float | None = None
    xscale: float | None = 1.0
    yscale: float | None = 1.0
    xin: float | None = None
    yin: float | None = None
    xout: float | None = None
    yout: float | None = None
    xshift: float | None = None
    yshift: float | None = None
    xmag: float | None = None
    ymag: float | None = None
    xrotation: float | None = None
    yrotation: float | None = None
    xsample: float = 1.0
    ysample: float = 1.0
    interpolant: str = "linear"
    nsinc: int = 0
    pixfrac: float = 1.0
    margin: int = NMARGIN
    boundary: str = "nearest"
    constant: float = 0.0
    fluxconserve: bool = True
    notes: list[str] = field(default_factory=list)

    def __post_init__(self):
        for name in ("xmin", "xmax", "ymin", "ymax", "xscale", "yscale", "xin", "yin",
                     "xout", "yout", "xshift", "yshift", "xmag", "ymag", "xrotation",
                     "yrotation", "constant", "xsample", "ysample"):
            v = getattr(self, name)
            if v is not None:
                setattr(self, name, f32(v))


def _r(v) -> f32:
    return f32(v)


def degtorad(v) -> f32:
    return f32(f32(v) / RADIAN)


def _nint(v) -> int:
    v = float(v)
    return int(math.floor(v + 0.5)) if v >= 0 else -int(math.floor(0.5 - v))


# ------------------------------------------------------------------ database

def read_record(path, name: str) -> list[list[str]]:
    """The lines of the record `name`, split in words, after its begin line.
    Records of the same name: the last one, as dtmap keeps it."""
    found = None
    current = None
    with open(path, encoding="utf-8", errors="replace") as fd:
        text = fd.read().splitlines(keepends=True)
    for line in text:
        words = line.split()
        if not words:
            if current is not None:
                current.append([])
            continue
        if words[0] == "begin":
            rest = line.split(None, 1)[1].strip() if len(words) > 1 else ""
            current = [] if rest == name else None
            if current is not None:
                found = current
            continue
        if current is not None:
            current.append(words)
    if found is None:
        raise GeotranError("Database record not found")
    return found


def _field(rec, name):
    for i, words in enumerate(rec):
        if words and words[0] == name:
            if len(words) < 2:
                raise GeotranError("Error in database field value")
            return i, words[1]
    raise GeotranError("Database field not found")


def dtgetr(rec, name) -> f32:
    _, v = _field(rec, name)
    try:
        return f32(float(v))
    except ValueError:
        raise GeotranError("Error in database field value") from None


def _coefficients(rec, name):
    i, v = _field(rec, name)
    n = int(float(v))
    xc, yc = [], []
    for words in rec[i + 1:i + 1 + n]:
        xc.append(float(f32(float(words[0]))) if len(words) > 0 else 0.0)
        yc.append(float(f32(float(words[1]))) if len(words) > 1 else 0.0)
    return n, xc, yc


# ------------------------------------------------------------ surfaces

def _rotmag(sx, sy, xscale, yscale, xrot, yrot):
    """geo_rotmagr: the plane's linear terms set to the scales and rotations."""
    xc, yc = gs.save(sx), gs.save(sy)
    cosx, sinx = f32(math.cos(float(xrot))), f32(math.sin(float(xrot)))
    cosy, siny = f32(math.cos(float(yrot))), f32(math.sin(float(yrot)))
    xscale, yscale = f32(xscale), f32(yscale)
    xc[9] = float(f32(xscale * cosx))
    xc[10] = float(f32(yscale * siny))
    yc[9] = float(f32(-xscale * sinx))
    yc[10] = float(f32(yscale * cosy))
    xrange = f32(sx.xmax - sx.xmin)
    yrange = f32(sy.ymax - sy.ymin)
    # IRAF's x branch multiplies by a yrange it has not set yet; the surface's
    # own is what it means.
    if sx.type != gs.POLYNOMIAL:
        xc[9] = float(f32(f32(f32(xc[9]) * xrange) / 2.0))
        xc[10] = float(f32(f32(f32(xc[10]) * f32(sx.ymax - sx.ymin)) / 2.0))
    if sy.type != gs.POLYNOMIAL:
        xrange = f32(sx.xmax - sx.xmin)
        yc[9] = float(f32(f32(f32(yc[9]) * xrange) / 2.0))
        yc[10] = float(f32(f32(f32(yc[10]) * yrange) / 2.0))
    return gs.restore(xc, real=True), gs.restore(yc, real=True)


def _xyshift(sx, sy, xshift, yshift):
    xc, yc = gs.save(sx), gs.save(sy)
    xc[8] = float(f32(f32(xc[8]) + f32(xshift)))
    yc[8] = float(f32(f32(yc[8]) + f32(yshift)))
    return gs.restore(xc, real=True), gs.restore(yc, real=True)


def _eval(sf, x, y) -> f32:
    return f32(gs.evaluate(sf, f32(x), f32(y)))


def _lcoeff(sx, sy):
    """geo_lcoeffr for the polynomial planes geo_format makes: shifts, scales and
    rotations (degrees), for the message."""
    xc, yc = sx.coeff, sy.coeff
    zero = f32(0.0)
    xshift = f32(f32(xc[0] + f32(xc[1] * zero)) + f32(xc[2] * zero))
    yshift = f32(f32(yc[0] + f32(yc[1] * zero)) + f32(yc[2] * zero))
    a, b = f32(xc[1]), f32(xc[sx.nxcoeff])
    c, d = f32(yc[1]), f32(yc[sy.nxcoeff])
    xscale = f32(math.sqrt(float(f32(f32(a * a) + f32(c * c)))))
    yscale = f32(math.sqrt(float(f32(f32(b * b) + f32(d * d)))))
    from .scombine import fp_equalr

    if fp_equalr(a, 0.0) and fp_equalr(c, 0.0):
        xrot = zero
    else:
        xrot = f32(f32(math.atan2(float(-c), float(a))) * RADIAN)
    if xrot < 0.0:
        xrot = f32(xrot + f32(360.0))
    if fp_equalr(b, 0.0) and fp_equalr(d, 0.0):
        yrot = zero
    else:
        yrot = f32(f32(math.atan2(float(b), float(d))) * RADIAN)
    if yrot < 0.0:
        yrot = f32(yrot + f32(360.0))
    return xshift, yshift, xscale, yscale, xrot, yrot


def message(s: Surfaces) -> str:
    v = _lcoeff(s.sx1, s.sy1)
    a = [float(x) for x in v]
    return (f"    xshift: {a[0]:.2f} yshift: {a[1]:.2f} xmag: {a[2]:.2f} ymag: {a[3]:.2f} "
            f"xrot: {a[4]:.2f} yrot: {a[5]:.2f}")


# ------------------------------------------------------------ the geometry

@dataclass
class Surfaces:
    sx1: gs.Surface
    sy1: gs.Surface
    sx2: gs.Surface | None = None
    sy2: gs.Surface | None = None


def _out_size(geo: Geo, ncols_in: int, nlines_in: int, ndim: int, absolute: bool):
    """The tail of geo_format and geo_dout: columns, lines and scales."""
    if geo.ncols is None:
        geo.ncols = ncols_in
    if ndim == 1:
        geo.nlines = 1
    elif geo.nlines is None:
        geo.nlines = nlines_in
    if geo.xscale is None:
        geo.xscale = f32(f32(geo.xmax - geo.xmin) / f32(geo.ncols - 1))
    else:
        q = f32(f32(geo.xmax - geo.xmin) / geo.xscale)
        geo.ncols = int(f32(abs(q) if absolute else q) + f32(1.0))
    if ndim == 1:
        geo.yscale = f32(1.0)
    elif geo.yscale is None:
        geo.yscale = f32(f32(geo.ymax - geo.ymin) / f32(geo.nlines - 1))
    else:
        q = f32(f32(geo.ymax - geo.ymin) / geo.yscale)
        geo.nlines = int(f32(abs(q) if absolute else q) + f32(1.0))


def from_database(geo: Geo, database, record: str, ncols_in: int, nlines_in: int,
                  ndim: int = 2) -> Surfaces:
    """geo_dformat: the surfaces of the record, with the output geometry."""
    rec = read_record(database, record)
    n, xc, yc = _coefficients(rec, "surface1")
    if n < 8:
        raise GeotranError("GSRESTORE: Illegal x order.")
    try:
        sx1 = gs.restore(xc, real=True)
        sy1 = gs.restore(yc, real=True)
    except gs.GsurfitError as err:
        raise GeotranError(str(err)) from None
    # geo_dout
    if geo.xmin is None:
        geo.xmin = f32(sx1.xmin)
    if geo.xmax is None:
        geo.xmax = f32(sx1.xmax)
    if geo.ymin is None:
        geo.ymin = f32(sy1.ymin)
    if geo.ymax is None:
        geo.ymax = f32(sy1.ymax)
    _out_size(geo, ncols_in, nlines_in, ndim, absolute=True)

    nsx1, nsy1 = sx1, sy1
    if geo.geomode == "distortion":
        nsx1, nsy1 = _rotmag(nsx1, nsy1, 1.0, 1.0, 0.0, 0.0)
    elif any(v is not None for v in (geo.xmag, geo.ymag, geo.xrotation, geo.yrotation)):
        # geo_dcoeff
        if geo.xmag is None:
            try:
                geo.xmag = dtgetr(rec, "xmag")
            except GeotranError:
                geo.xmag = dtgetr(rec, "xscale")
        if geo.ymag is None:
            try:
                geo.ymag = dtgetr(rec, "ymag")
            except GeotranError:
                geo.ymag = dtgetr(rec, "yscale")
        geo.xrotation = degtorad(dtgetr(rec, "xrotation") if geo.xrotation is None
                                 else geo.xrotation)
        geo.yrotation = degtorad(dtgetr(rec, "yrotation") if geo.yrotation is None
                                 else geo.yrotation)
        nsx1, nsy1 = _rotmag(nsx1, nsy1, geo.xmag, geo.ymag, geo.xrotation, geo.yrotation)
    # geo_dshift
    if geo.xout is None:
        geo.xout = f32(f32(geo.xmax + geo.xmin) / f32(2.0))
    if geo.yout is None:
        geo.yout = f32(f32(geo.ymax + geo.ymin) / f32(2.0))
    if geo.xin is None:
        geo.xin = _eval(nsx1, geo.xout, geo.yout)
    if geo.yin is None:
        geo.yin = _eval(nsy1, geo.xout, geo.yout)
    if geo.xshift is None:
        geo.xshift = f32(geo.xin - _eval(nsx1, geo.xout, geo.yout))
    if geo.yshift is None:
        geo.yshift = f32(geo.yin - _eval(nsy1, geo.xout, geo.yout))
    nsx1, nsy1 = _xyshift(nsx1, nsy1, geo.xshift, geo.yshift)

    sx2 = sy2 = None
    n2, xc2, yc2 = _coefficients(rec, "surface2")
    if n2 > 0 and geo.geomode in ("geometric", "distortion"):
        try:
            sx2 = gs.restore(xc2, real=True)
        except (gs.GsurfitError, IndexError, ValueError):
            sx2 = None
        try:
            sy2 = gs.restore(yc2, real=True)
        except (gs.GsurfitError, IndexError, ValueError):
            sy2 = None
    return Surfaces(nsx1, nsy1, sx2, sy2)


def from_parameters(geo: Geo, ncols_in: int, nlines_in: int, ndim: int = 2) -> Surfaces:
    """geo_format: no database, the transformation from xmag, xrotation, xshift..."""
    if geo.xmag is None:
        geo.xmag = f32(1.0)
    if ndim == 1 or geo.ymag is None:
        geo.ymag = f32(1.0)
    geo.xrotation = degtorad(0.0 if ndim == 1 or geo.xrotation is None else geo.xrotation)
    geo.yrotation = degtorad(0.0 if ndim == 1 or geo.yrotation is None else geo.yrotation)
    xmax = ymax = None
    if (geo.xmax is not None and geo.xmax <= 0.0) or (geo.ymax is not None
                                                      and geo.ymax <= 0.0):
        # cos and sin are the C library's, in double, and so is what multiplies them; each
        # term is rounded to single where IRAF takes its absolute value.
        def term(turn, angle, n, mag):
            return abs(f32(turn(float(angle)) * n / float(mag)))

        xmax = f32(term(math.cos, geo.xrotation, ncols_in, geo.xmag)
                   + term(math.sin, geo.yrotation, nlines_in, geo.ymag))
        ymax = f32(term(math.sin, geo.xrotation, ncols_in, geo.xmag)
                   + term(math.cos, geo.yrotation, nlines_in, geo.ymag))
    geo.xmin = f32(1.0) if geo.xmin is None else max(f32(1.0), geo.xmin)
    if geo.xmax is None:
        geo.xmax = f32(ncols_in)
    elif geo.xmax <= 0.0:
        geo.xmax = xmax
    geo.ymin = f32(1.0) if geo.ymin is None else max(f32(1.0), geo.ymin)
    if geo.ymax is None:
        geo.ymax = f32(nlines_in)
    elif geo.ymax <= 0.0:
        geo.ymax = ymax
    _out_size(geo, ncols_in, nlines_in, ndim, absolute=False)
    if ndim == 1:
        sx1 = gs.init(gs.POLYNOMIAL, 2, 2, gs.XNONE, geo.xmin, geo.xmax, 0.5, 1.5, real=True)
        sy1 = gs.init(gs.POLYNOMIAL, 2, 2, gs.XNONE, geo.xmin, geo.xmax, 0.5, 1.5, real=True)
    else:
        sx1 = gs.init(gs.POLYNOMIAL, 2, 2, gs.XNONE, geo.xmin, geo.xmax, geo.ymin,
                      geo.ymax, real=True)
        sy1 = gs.init(gs.POLYNOMIAL, 2, 2, gs.XNONE, geo.xmin, geo.xmax, geo.ymin,
                      geo.ymax, real=True)
    for sf in (sx1, sy1):
        sf.coeff = np.zeros(sf.ncoeff, dtype=np.float32)
    sx1, sy1 = _rotmag(sx1, sy1, geo.xmag, geo.ymag, geo.xrotation, geo.yrotation)
    # geo_shift
    if geo.xout is None:
        geo.xout = f32(f32(geo.xmax + geo.xmin) / f32(2.0))
    if geo.yout is None:
        geo.yout = f32(f32(geo.ymax + geo.ymin) / f32(2.0))
    if geo.xin is None:
        geo.xin = f32(f32(f32(ncols_in) + f32(1.0)) / f32(2.0))
    if geo.yin is None:
        geo.yin = f32(f32(f32(nlines_in) + f32(1.0)) / f32(2.0))
    if geo.xshift is not None:
        geo.xout = f32(geo.xin + geo.xshift)
    if geo.yshift is not None:
        geo.yout = f32(geo.yin + geo.yshift)
    geo.xshift = f32(geo.xin - _eval(sx1, geo.xout, geo.yout))
    geo.yshift = f32(geo.yin - _eval(sy1, geo.xout, geo.yout))
    sx1, sy1 = _xyshift(sx1, sy1, geo.xshift, geo.yshift)
    return Surfaces(sx1, sy1)


# ------------------------------------------------------------ resampling

def _ref(geo: Geo, n_total: int, n: int, vmin, vmax, lo, hi, scale) -> np.ndarray:
    """geo_ref, GT_ONE: the reference coordinates of the output pixels."""
    if n == 1:
        return np.array([min(hi, max(lo, f32(f32(vmin + vmax) / f32(2.0))))], dtype=f32)
    d = f32(-scale) if vmin > vmax else f32(scale)
    if n != n_total:
        d = f32(f32(f32(d * f32(n_total - 1.0)) / f32(n - 1.0)))
    i = np.arange(n, dtype=f32)
    v = (vmin + (i * d).astype(f32)).astype(f32)
    return np.minimum(hi, np.maximum(lo, v)).astype(f32)


def _vector(sf1, sf2, x, y) -> np.ndarray:
    v = gs.vector(sf1, x, y).astype(f32)
    if sf2 is not None:
        v = (v + gs.vector(sf2, x, y).astype(f32)).astype(f32)
    return v


def _minmax(xref, yref, s: Surfaces):
    """geo_minmax: the extent of the input a block needs."""
    xmin = ymin = MAX_REAL
    xmax = ymax = -MAX_REAL
    n = len(yref)
    for j in range(n):
        if j == 0 or j == n - 1:
            y = np.full(xref.size, yref[j], dtype=f32)
            xin = _vector(s.sx1, s.sx2, xref, y)
            yin = _vector(s.sy1, s.sy2, xref, y)
            xmin, xmax = min(xmin, xin.min()), max(xmax, xin.max())
            ymin, ymax = min(ymin, yin.min()), max(ymax, yin.max())
        else:
            xs = (xref[0], xref[-1])
            x1, x2 = (_eval(s.sx1, x, yref[j]) for x in xs)
            if s.sx2 is not None:
                x1 = f32(x1 + _eval(s.sx2, xs[0], yref[j]))
                x2 = f32(x2 + _eval(s.sx2, xs[1], yref[j]))
            xmin, xmax = min(xmin, x1, x2), max(xmax, x1, x2)
            y1, y2 = (_eval(s.sy1, x, yref[j]) for x in xs)
            if s.sy2 is not None:
                y1 = f32(y1 + _eval(s.sy2, xs[0], yref[j]))
                y2 = f32(y2 + _eval(s.sy2, xs[1], yref[j]))
            ymin, ymax = min(ymin, y1, y2), max(ymax, y1, y2)
    return f32(xmin), f32(xmax), f32(ymin), f32(ymax)


def touches(geo: Geo, s: Surfaces, ncols_in: int, nlines_in: int, n: int = 200) -> bool:
    """Whether some of the output falls inside the input image, looking at n x n places."""
    def places(size, vmin, vmax, lo, hi, scale):
        ref = _ref(geo, size, size, vmin, vmax, f32(lo), f32(hi), scale)
        return ref[np.unique(np.linspace(0, size - 1, min(n, size)).astype(int))]

    x = places(geo.ncols, geo.xmin, geo.xmax, s.sx1.xmin, s.sx1.xmax, geo.xscale)
    for y in places(geo.nlines, geo.ymin, geo.ymax, s.sx1.ymin, s.sx1.ymax, geo.yscale):
        line = np.full(x.size, y, dtype=f32)
        xin, yin = _vector(s.sx1, s.sx2, x, line), _vector(s.sy1, s.sy2, x, line)
        if ((xin >= 0.5) & (xin <= ncols_in + 0.5) & (yin >= 0.5)
                & (yin <= nlines_in + 0.5)).any():
            return True
    return False


def _jfactor(sx1, sy1) -> f32:
    """geo_jfactor: the Jacobian at the centre (and, as IRAF has it, at ymin)."""
    xval = f32(f32(sx1.xmin + sx1.xmax) / f32(2.0))
    yval = f32(1.0) if sy1 is None else f32(f32(sy1.ymin + sy1.ymin) / f32(2.0))
    x, y = np.array([xval], dtype=f32), np.array([yval], dtype=f32)
    xx = f32(gs.derivative(sx1, x, y, 1, 0)[0])
    if sy1 is None:
        xy, yy, yx = f32(0.0), f32(1.0), f32(0.0)
    else:
        xy = f32(gs.derivative(sx1, x, y, 0, 1)[0])
        yx = f32(gs.derivative(sy1, x, y, 1, 0)[0])
        yy = f32(gs.derivative(sy1, x, y, 0, 1)[0])
    return f32(abs(f32(f32(xx * yy) - f32(xy * yx))))


def _gsflux(xref, y, buf, s: Surfaces, ndim):
    """geo_gsflux: each pixel times the Jacobian of the summed surfaces."""
    sx = gs.add(s.sx1, s.sx2) if s.sx2 is not None else s.sx1
    sy = None if ndim == 1 else (gs.add(s.sy1, s.sy2) if s.sy2 is not None else s.sy1)
    yv = np.full(xref.size, y, dtype=f32)
    if sy is None:
        jacob = gs.derivative(sx, xref, yv, 1, 0).astype(f32)
    else:
        d1 = gs.derivative(sx, xref, yv, 1, 0).astype(f32)
        d2 = gs.derivative(sy, xref, yv, 0, 1).astype(f32)
        jacob = (d1 * d2).astype(f32)
        d1 = gs.derivative(sx, xref, yv, 0, 1).astype(f32)
        d2 = gs.derivative(sy, xref, yv, 1, 0).astype(f32)
        jacob = (jacob - (d1 * d2).astype(f32)).astype(f32)
    return (buf * np.abs(jacob)).astype(f32)


def _interp(geo: Geo):
    """msitype and msisinit: the interpolant's kind and what it needs."""
    from . import msi as M

    kind, width, nincr, shift = M.msitype(geo.interpolant)
    if not kind:
        raise GeotranError("MSIINIT: Illegal interpolant.")
    geo.nsinc = width
    return kind, M.msisinit(kind, width, nincr, shift)


def _margin(geo: Geo, kind: str, s: Surfaces) -> int:
    """geo_margset."""
    if kind == "spline3":
        return NMARGIN_SPLINE3
    if kind in ("sinc", "lsinc"):
        return geo.nsinc
    if kind != "drizzle":
        return NMARGIN
    sx, sy = _summed(s.sx1, s.sx2), _summed(s.sy1, s.sy2)
    xmin, xmax, ymin, ymax = geo.xmin, geo.xmax, geo.ymin, geo.ymax

    def dist(a, b, n):
        (x1, y1), (x2, y2) = a, b
        dx, dy = f32(x1 - x2), f32(y1 - y2)
        return f32(math.sqrt(float(f32(f32(dx * dx) + f32(dy * dy)))) / n)

    def at(x, y):
        return _eval(sx, x, y), _eval(sy, x, y)

    ymid = f32(f32(ymin + ymax) / f32(2.0))
    xmid = f32(f32(xmin + xmax) / f32(2.0))
    d = [dist(at(xmin, ymin), at(xmax, ymin), geo.ncols),
         dist(at(xmax, ymax), at(xmax, ymin), geo.nlines),
         dist(at(xmax, ymax), at(xmin, ymax), geo.ncols),
         dist(at(xmin, ymin), at(xmin, ymax), geo.nlines),
         dist(at(xmin, ymid), at(xmax, ymid), geo.ncols),
         dist(at(xmid, ymin), at(xmid, ymax), geo.nlines)]
    return int(max(float(NMARGIN), *map(float, d)))


def _fit(kind: str, extras: dict, buf):
    from . import msi as M

    fit = M.msifit(kind, buf)
    for key, value in extras.items():
        setattr(fit, key, value)
    return fit


def _four_ref(geo: Geo, c1: int, c2: int, n_total: int, vmin, vmax, lo, hi, scale,
              axis: str) -> np.ndarray:
    """geo_ref, GT_FOUR: each pixel's corners, (lo, hi, hi, lo) in x and
    (lo, lo, hi, hi) in y, from its edges at -1.5 and -0.5 of a step."""
    d = f32(-scale) if vmin > vmax else f32(scale)
    i = np.arange(c1, c2 + 1)
    a = np.minimum(hi, np.maximum(lo, (vmin + ((i - 1.5).astype(f32) * d).astype(f32))
                                  .astype(f32))).astype(f32)
    b = np.minimum(hi, np.maximum(lo, (vmin + ((i - 0.5).astype(f32) * d).astype(f32))
                                  .astype(f32))).astype(f32)
    if n_total == 1:
        a = np.full(i.size, min(hi, max(lo, vmin)), dtype=f32)
        b = np.full(i.size, min(hi, max(lo, vmax)), dtype=f32)
    pattern = (a, b, b, a) if axis == "x" else (a, a, b, b)
    return np.column_stack(pattern).ravel().astype(f32)


def _four_sample(n_total: int, nsample: int, c1: int, c2: int, axis: str) -> np.ndarray:
    """geo_sample, GT_FOUR."""
    i = np.arange(c1, c2 + 1)
    if n_total == 1:
        a, b = np.full(i.size, f32(0.5)), np.full(i.size, f32(1.5))
    else:
        def edge(off):
            v = ((f32(nsample - 1) * (i + off).astype(f32)).astype(f32)
                 + f32(n_total - nsample)).astype(f32)
            v = (v / f32(n_total - 1)).astype(f32)
            return np.minimum(f32(nsample), np.maximum(f32(1.0), v)).astype(f32)
        a, b = edge(-0.5), edge(0.5)
    pattern = (a, b, b, a) if axis == "x" else (a, a, b, b)
    return np.column_stack(pattern).ravel().astype(f32)


def transform(data: np.ndarray, geo: Geo, s: Surfaces, nxblock: int = 512,
              nyblock: int = 512) -> np.ndarray:
    """geo_imtran / geo_tran: the output image, single precision."""
    from . import msi as M
    from .imshift import _extended

    data = np.asarray(data, dtype=f32)
    if data.ndim != 2:
        raise GeotranError("harwood's geotran resamples two-dimensional images")
    nl_in, nc_in = data.shape
    kind, extras = _interp(geo)
    ncols, nlines = geo.ncols, geo.nlines
    if ncols < 1 or nlines < 1:
        raise GeotranError("the output image has no pixels")
    geo.margin = _margin(geo, kind, s)
    lo_x, hi_x = f32(s.sx1.xmin), f32(s.sx1.xmax)
    lo_y, hi_y = f32(s.sx1.ymin), f32(s.sx1.ymax)
    xref = _ref(geo, ncols, ncols, geo.xmin, geo.xmax, f32(s.sx1.xmin), f32(s.sx1.xmax),
                geo.xscale)
    yref = _ref(geo, nlines, nlines, geo.ymin, geo.ymax, f32(s.sx1.ymin), f32(s.sx1.ymax),
                geo.yscale)
    out = np.empty((nlines, ncols), dtype=f32)
    if ncols <= nxblock and nlines <= nyblock:
        blocks = [(1, ncols, 1, nlines)]
    else:
        blocks = [(c1, min(c1 + nxblock - 1, ncols), l1, min(l1 + nyblock - 1, nlines))
                  for l1 in range(1, nlines + 1, nyblock)
                  for c1 in range(1, ncols + 1, nxblock)]
    jf = None
    factor = f32(geo.xscale * geo.yscale)
    for c1, c2, l1, l2 in blocks:
        xr, yr = xref[c1 - 1:c2], yref[l1 - 1:l2]
        xmin, xmax, ymin, ymax = _minmax(xr, yr, s)
        imc1 = int(xmin) - geo.margin
        if imc1 <= 0:
            imc1 -= 1
        imc2 = _nint(xmax) + geo.margin + 1
        iml1 = int(ymin) - geo.margin
        if iml1 <= 0:
            iml1 -= 1
        iml2 = _nint(ymax) + geo.margin + 1
        pad = max(0, 1 - imc1, 1 - iml1, imc2 - nc_in, iml2 - nl_in)
        ext = _extended(data, pad, geo.boundary, geo.constant) if pad else data
        buf = ext[iml1 - 1 + pad:iml2 + pad, imc1 - 1 + pad:imc2 + pad]
        fit = _fit(kind, extras, buf)
        if kind == "drizzle":
            txref = _four_ref(geo, c1, c2, ncols, geo.xmin, geo.xmax, lo_x, hi_x,
                              geo.xscale, "x")
            tyref = _four_ref(geo, l1, l2, nlines, geo.ymin, geo.ymax, lo_y, hi_y,
                              geo.yscale, "y")
        for j in range(l1, l2 + 1):
            if kind == "drizzle":
                xa = txref
                y = np.tile(tyref[4 * (j - l1):4 * (j - l1) + 4], c2 - c1 + 1)
            else:
                xa = xr
                y = np.full(xr.size, yref[j - 1], dtype=f32)
            xin = _vector(s.sx1, s.sx2, xa, y)
            if imc1 != 1:
                xin = (xin + f32(-imc1 + 1)).astype(f32)
            yin = _vector(s.sy1, s.sy2, xa, y)
            if iml1 != 1:
                yin = (yin + f32(-iml1 + 1)).astype(f32)
            row = M.msivector(fit, xin, yin).astype(f32)
            if geo.fluxconserve:
                if geo.geomode == "linear" or (s.sx2 is None and s.sy2 is None):
                    if jf is None:
                        jf = f32(factor * _jfactor(s.sx1, s.sy1))
                    row = (row * jf).astype(f32)
                else:
                    row = _gsflux(xr, yref[j - 1], row, s, 2)
                    row = (row * factor).astype(f32)
            out[j - 1, c1 - 1:c2] = row
    return out


def _sample(n_total: int, nsample: int) -> np.ndarray:
    """geo_sample, GT_ONE: where each output pixel falls on the sampled grid."""
    if n_total == 1:
        return np.array([1.0], dtype=f32)
    i = np.arange(1, n_total + 1)
    v = (((nsample - 1) * i + (n_total - nsample)).astype(f32)
         / f32(n_total - 1)).astype(f32)
    return np.minimum(f32(nsample), np.maximum(f32(1.0), v)).astype(f32)


def _summed(sf1, sf2):
    return gs.add(sf1, sf2) if sf2 is not None else sf1


def _jacobian(sx, sy, x, y) -> np.ndarray:
    """geo_jgsvector."""
    if sy is None:
        return gs.derivative(sx, x, y, 1, 0).astype(f32)
    d1 = gs.derivative(sx, x, y, 1, 0).astype(f32)
    d2 = gs.derivative(sy, x, y, 0, 1).astype(f32)
    out = (d1 * d2).astype(f32)
    d1 = gs.derivative(sx, x, y, 0, 1).astype(f32)
    d2 = gs.derivative(sy, x, y, 1, 0).astype(f32)
    return (out - (d1 * d2).astype(f32)).astype(f32)


def transform_sampled(data: np.ndarray, geo: Geo, s: Surfaces, nxblock: int = 512,
                      nyblock: int = 512) -> np.ndarray:
    """geo_simtran / geo_stran: the surfaces evaluated on a grid every xsample by
    ysample pixels, and bilinearly interpolated in between."""
    from . import msi as M
    from .imshift import _extended

    data = np.asarray(data, dtype=f32)
    nl_in, nc_in = data.shape
    kind, extras = _interp(geo)
    ncols, nlines = geo.ncols, geo.nlines
    geo.margin = _margin(geo, kind, s)
    nxs = 1 if ncols == 1 else int(f32(f32(ncols) / geo.xsample))
    nys = 1 if nlines == 1 else int(f32(f32(nlines) / geo.ysample))
    lo_x, hi_x = f32(s.sx1.xmin), f32(s.sx1.xmax)
    lo_y, hi_y = f32(s.sx1.ymin), f32(s.sx1.ymax)
    xs = _ref(geo, ncols, nxs, geo.xmin, geo.xmax, lo_x, hi_x, geo.xscale)
    ys = _ref(geo, nlines, nys, geo.ymin, geo.ymax, lo_y, hi_y, geo.yscale)
    xinterp = _sample(ncols, nxs)
    yinterp = _sample(nlines, nys)
    sxs, sys_ = _summed(s.sx1, s.sx2), _summed(s.sy1, s.sy2)
    jsx, jsy = sxs, sys_
    distorted = not (geo.geomode == "linear" or (s.sx2 is None and s.sy2 is None))
    factor = f32(geo.xscale * geo.yscale)
    jf = None
    out = np.empty((nlines, ncols), dtype=f32)
    blocked = not (ncols <= nxblock and nlines <= nyblock)
    rows = range(1, nlines + 1, nyblock) if blocked else [1]
    for l1 in rows:
        l2 = min(l1 + nyblock - 1, nlines) if blocked else nlines
        if blocked:
            line1 = max(1, min(nys - 1, int(yinterp[l1 - 1])))
            line2 = min(nys, int(f32(yinterp[l2 - 1] + f32(1.0))))
        else:
            line1, line2 = 1, nys

        def grid(fn, line1=line1, line2=line2):
            return np.array([fn(np.full(nxs, ys[i - 1], dtype=f32))
                             for i in range(line1, line2 + 1)], dtype=f32)

        xmsi = M.msifit("linear", grid(lambda y: gs.vector(sxs, xs, y).astype(f32)))
        ymsi = M.msifit("linear", grid(lambda y: gs.vector(sys_, xs, y).astype(f32)))
        jmsi = None
        if geo.fluxconserve and distorted:
            jmsi = M.msifit("linear", grid(lambda y: _jacobian(jsx, jsy, xs, y)))
        y0 = line1
        cols = range(1, ncols + 1, nxblock) if blocked else [1]
        for c1 in cols:
            c2 = min(c1 + nxblock - 1, ncols) if blocked else ncols
            xr = xinterp[c1 - 1:c2]
            # geo_iminmax
            xmin = ymin = MAX_REAL
            xmax = ymax = -MAX_REAL
            for j in range(l1, l2 + 1):
                yy = f32(yinterp[j - 1] + f32(-y0 + 1))
                if j in (l1, l2):
                    xv = (xr + f32(0.0)).astype(f32)
                    yv = np.full(xv.size, yy, dtype=f32)
                    xin = M.msivector(xmsi, xv, yv)
                    yin = M.msivector(ymsi, xv, yv)
                    xmin, xmax = min(xmin, xin.min()), max(xmax, xin.max())
                    ymin, ymax = min(ymin, yin.min()), max(ymax, yin.max())
                else:
                    ends = np.array([xr[0], xr[-1]], dtype=f32)
                    yv = np.full(2, yy, dtype=f32)
                    x12 = M.msivector(xmsi, ends, yv)
                    y12 = M.msivector(ymsi, ends, yv)
                    xmin, xmax = min(xmin, x12.min()), max(xmax, x12.max())
                    ymin, ymax = min(ymin, y12.min()), max(ymax, y12.max())
            imc1 = int(xmin) - geo.margin
            if imc1 <= 0:
                imc1 -= 1
            imc2 = _nint(xmax) + geo.margin + 1
            iml1 = int(ymin) - geo.margin
            if iml1 <= 0:
                iml1 -= 1
            iml2 = _nint(ymax) + geo.margin + 1
            pad = max(0, 1 - imc1, 1 - iml1, imc2 - nc_in, iml2 - nl_in)
            ext = _extended(data, pad, geo.boundary, geo.constant) if pad else data
            fit = _fit(kind, extras,
                       ext[iml1 - 1 + pad:iml2 + pad, imc1 - 1 + pad:imc2 + pad])
            xv = (xr + f32(0.0)).astype(f32)
            if kind == "drizzle":
                tx = (_four_sample(ncols, nxs, c1, c2, "x") + f32(0.0)).astype(f32)
                ty = _four_sample(nlines, nys, l1, l2, "y")
            for j in range(l1, l2 + 1):
                yv = np.full(xv.size, f32(yinterp[j - 1] + f32(-y0 + 1)), dtype=f32)
                if kind == "drizzle":
                    yd = np.tile(ty[4 * (j - l1):4 * (j - l1) + 4], c2 - c1 + 1)
                    yd = (yd + f32(-y0 + 1)).astype(f32)
                    xin = M.msivector(xmsi, tx, yd)
                    yin = M.msivector(ymsi, tx, yd)
                else:
                    xin = M.msivector(xmsi, xv, yv)
                    yin = M.msivector(ymsi, xv, yv)
                if imc1 != 1:
                    xin = (xin + f32(-imc1 + 1)).astype(f32)
                if iml1 != 1:
                    yin = (yin + f32(-iml1 + 1)).astype(f32)
                row = M.msivector(fit, xin, yin).astype(f32)
                if geo.fluxconserve:
                    if not distorted:
                        if jf is None:
                            jf = f32(factor * _jfactor(s.sx1, s.sy1))
                        row = (row * jf).astype(f32)
                    else:
                        jac = M.msivector(jmsi, xv, yv)
                        row = (row * np.abs(jac)).astype(f32)
                        row = (row * factor).astype(f32)
                out[j - 1, c1 - 1:c2] = row
    return out


# ------------------------------------------------------------ the WCS

def wcs_terms(geo: Geo, s: Surfaces):
    """geo_gwcs: the linear part of the transformation, output pixel to input
    pixel, as (ltm[2,2], ltv[2]) in double, IRAF's indices."""
    xc, yc = gs.save(s.sx1), gs.save(s.sy1)
    xrange = f32(s.sx1.xmax - s.sx1.xmin)
    yrange = f32(s.sy1.ymax - s.sy1.ymin)
    if s.sx1.type != gs.POLYNOMIAL:
        xc[9] = float(f32(f32(f32(xc[9]) * f32(2.0)) / xrange))
        xc[10] = float(f32(f32(f32(xc[10]) * f32(2.0)) / yrange))
    if s.sy1.type != gs.POLYNOMIAL:
        yc[9] = float(f32(f32(f32(yc[9]) * f32(2.0)) / xrange))
        yc[10] = float(f32(f32(f32(yc[10]) * f32(2.0)) / yrange))
    ltv = [float(f32(xc[8])), float(f32(yc[8]))]
    ltm = np.array([[f32(xc[9]), f32(yc[9])], [f32(xc[10]), f32(yc[10])]], dtype=float)
    # ltm[a-1, b-1] is IRAF's ltm[a, b]
    xmin, ymin = float(geo.xmin), float(geo.ymin)
    xscale = float(-geo.xscale if geo.xmin > geo.xmax else geo.xscale)
    yscale = float(-geo.yscale if geo.ymin > geo.ymax else geo.yscale)
    ltv[0] = (ltv[0] + ltm[0, 0] * xmin + ltm[1, 0] * ymin - ltm[0, 0] * xscale
              - ltm[1, 0] * yscale)
    ltv[1] = (ltv[1] + ltm[0, 1] * xmin + ltm[1, 1] * ymin - ltm[0, 1] * xscale
              - ltm[1, 1] * yscale)
    ltm[0, 0] *= xscale
    ltm[1, 0] *= yscale
    ltm[0, 1] *= xscale
    ltm[1, 1] *= yscale
    return ltm, np.array(ltv)


def update_header(header, geo: Geo, s: Surfaces, source=None) -> None:
    """What t_geotran does to a NEW_COPY's WCS: mw_openim on the input,
    mw_translate by the inverse of the linear part (geo_swcs), mw_saveim on the
    output (core.imwcs: zeros not written, WAT cards, CD and CRPIX moved).
    source is the input's header; by default the output's own, which is a
    copy of it."""
    from . import imwcs
    from .imwcs import _vmul

    mw = imwcs.loadim(source if source is not None else header)
    ltm, ltv = wcs_terms(geo, s)
    ldim = 2
    R = ltm.T                                   # IRAF's ltm[i, j] in row form
    if int(header.get("NAXIS", 2)) == 1:
        ldim = 1
        R = R[:1, :1]
        ltv = ltv[:1]
    nltm = np.linalg.inv(R)                     # LAPACK, as mw_invertd
    nltv = -_vmul(nltm, ltv)
    pdim = mw.ndim
    if pdim < ldim:
        return
    L = np.eye(pdim)
    v2 = np.zeros(pdim)
    L[:ldim, :ldim] = nltm
    v2[:ldim] = nltv
    # mw_translated with ltv_1 = 0, then mw_axtran: N = L . O, v = v2 + L . ov
    old, oldv = mw.ltm.copy(), mw.ltv.copy()
    new = old.copy()
    newv = oldv.copy()
    for j in range(ldim):
        for i in range(ldim):
            acc = 0.0
            for k in range(ldim):
                acc = acc + L[j, k] * old[k, i]
            new[j, i] = acc
    for j in range(ldim):
        acc = v2[j]
        for i in range(ldim):
            acc = acc + L[j, i] * oldv[i]
        newv[j] = acc
    mw.ltm, mw.ltv = new, newv
    imwcs.saveim(mw, header)
