"""IRAF's geoxytran (images.immatch), ported: coordinate lists put through the
transformation geomap fitted, forward or back.

From iraf-community 2.18, pkg/images/immatch/src/geometry: t_geoxytran.x,
geoxytran.gx (the surfaces from the record or from the parameters),
geofunc.gx and trinvert.x (the inverse, by Newton's method in double).

As IRAF:

- forward, in real or double as calctype says, the record's coefficients read
  in that precision;
- backward, always in double, iterating from the centre of the fit and from
  each point's answer to the next, a step damped by 1 - 0.5/i, until both
  corrections are below a ten-billionth of the x range;
- with no database the transformation is xmag, xrotation (taken the other
  way round from geotran's), xshift... on surfaces whose range is +-MAX_REAL,
  so going backward stops after one damped step: half way.

Translated from IRAF, Copyright (c) 1986 Association of Universities for
Research in Astronomy Inc.; the notice it is distributed under is in
LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import gsurfit as gs
from .geotran import RADIAN, GeotranError, _field, read_record

f32 = np.float32
MAX_REAL = float(f32(3.402823e38))
MAX_ITERATE = 20
FUDGE = 0.5


@dataclass
class Params:
    """The parameters that change the transformation; None is INDEF."""

    geometry: str = "geometric"
    xref: float | None = None
    yref: float | None = None
    xmag: float | None = None
    ymag: float | None = None
    xrotation: float | None = None
    yrotation: float | None = None
    xout: float | None = None
    yout: float | None = None
    xshift: float | None = None
    yshift: float | None = None


@dataclass
class Transform:
    sx1: gs.Surface
    sy1: gs.Surface
    sx2: gs.Surface | None
    sy2: gs.Surface | None
    real: bool


def _t(real):
    return f32 if real else float


def _degtorad(v, real):
    t = _t(real)
    return t(t(v) / RADIAN) if real else float(v) / float(RADIAN)


def _rotmag(sx, sy, xscale, yscale, xrot, yrot, real):
    t = _t(real)
    xc, yc = gs.save(sx), gs.save(sy)
    cosx, sinx = t(math.cos(float(xrot))), t(math.sin(float(xrot)))
    cosy, siny = t(math.cos(float(yrot))), t(math.sin(float(yrot)))
    xscale, yscale = t(xscale), t(yscale)
    xc[9] = float(t(xscale * cosx))
    xc[10] = float(t(yscale * siny))
    yc[9] = float(t(-xscale * sinx))
    yc[10] = float(t(yscale * cosy))
    if sx.type != gs.POLYNOMIAL:
        xrange = t(sx.xmax - sx.xmin)
        yrange = t(sx.ymax - sx.ymin)
        xc[9] = float(t(float(t(t(xc[9]) * xrange)) / 2.0))
        xc[10] = float(t(float(t(t(xc[10]) * yrange)) / 2.0))
    if sy.type != gs.POLYNOMIAL:
        xrange = t(sx.xmax - sx.xmin)
        yrange = t(sy.ymax - sy.ymin)
        yc[9] = float(t(float(t(t(yc[9]) * xrange)) / 2.0))
        yc[10] = float(t(float(t(t(yc[10]) * yrange)) / 2.0))
    return gs.restore(xc, real=real), gs.restore(yc, real=real)


def _xyshift(sx, sy, xshift, yshift, real):
    t = _t(real)
    xc, yc = gs.save(sx), gs.save(sy)
    xc[8] = float(t(t(xc[8]) + t(xshift)))
    yc[8] = float(t(t(yc[8]) + t(yshift)))
    return gs.restore(xc, real=real), gs.restore(yc, real=real)


def _eval(sf, x, y, real):
    t = _t(real)
    return t(gs.evaluate(sf, t(x), t(y)))


def _coefficients(rec, name, real):
    i, v = _field(rec, name)
    n = int(float(v))
    t = _t(real)
    xc, yc = [], []
    for words in rec[i + 1:i + 1 + n]:
        xc.append(float(t(float(words[0]))) if len(words) > 0 else 0.0)
        yc.append(float(t(float(words[1]))) if len(words) > 1 else 0.0)
    return n, xc, yc


def _dtgetr(rec, name) -> float:
    _, v = _field(rec, name)
    try:
        return float(f32(float(v)))
    except ValueError:
        raise GeotranError("Error in database field value") from None


def from_parameters(p: Params, real: bool) -> Transform:
    """geo_linit."""
    t = _t(real)
    sx1 = gs.init(gs.POLYNOMIAL, 2, 2, gs.XNONE, -MAX_REAL, MAX_REAL, -MAX_REAL, MAX_REAL,
                  real=real)
    sy1 = gs.init(gs.POLYNOMIAL, 2, 2, gs.XNONE, -MAX_REAL, MAX_REAL, -MAX_REAL, MAX_REAL,
                  real=real)
    xmag = t(1.0) if p.xmag is None else t(p.xmag)
    ymag = t(1.0) if p.ymag is None else t(p.ymag)
    xrot = -_degtorad(0.0 if p.xrotation is None else p.xrotation, real)
    yrot = -_degtorad(0.0 if p.yrotation is None else p.yrotation, real)
    sx1, sy1 = _rotmag(sx1, sy1, xmag, ymag, xrot, yrot, real)
    xref = t(0.0) if p.xref is None else t(p.xref)
    yref = t(0.0) if p.yref is None else t(p.yref)
    xout = _eval(sx1, xref, yref, real) if p.xout is None else t(p.xout)
    yout = _eval(sy1, xref, yref, real) if p.yout is None else t(p.yout)
    xshift = t(xout - _eval(sx1, xref, yref, real)) if p.xshift is None else t(p.xshift)
    yshift = t(yout - _eval(sy1, xref, yref, real)) if p.yshift is None else t(p.yshift)
    sx1, sy1 = _xyshift(sx1, sy1, xshift, yshift, real)
    return Transform(sx1, sy1, None, None, real)


def from_database(database, record: str, p: Params, real: bool) -> Transform:
    """geo_sinit."""
    t = _t(real)
    rec = read_record(database, record)
    _, xc, yc = _coefficients(rec, "surface1", real)
    try:
        sx1 = gs.restore(xc, real=real)
        sy1 = gs.restore(yc, real=real)
    except (gs.GsurfitError, IndexError) as err:
        raise GeotranError(str(err)) from None
    if p.geometry == "distortion":
        sx1, sy1 = _rotmag(sx1, sy1, 1.0, 1.0, 0.0, 0.0, real)
    elif any(v is not None for v in (p.xmag, p.ymag, p.xrotation, p.yrotation)):
        xmag = t(_dtgetr(rec, "xmag")) if p.xmag is None else t(p.xmag)
        ymag = t(_dtgetr(rec, "ymag")) if p.ymag is None else t(p.ymag)
        xrot = _degtorad(t(_dtgetr(rec, "xrotation")) if p.xrotation is None
                         else p.xrotation, real)
        yrot = _degtorad(t(_dtgetr(rec, "yrotation")) if p.yrotation is None
                         else p.yrotation, real)
        sx1, sy1 = _rotmag(sx1, sy1, xmag, ymag, xrot, yrot, real)
    # geo_dxyshift
    two = t(2.0)
    xref = (t(t(t(sx1.xmin) + t(sx1.xmax)) / two) if p.xref is None else t(p.xref))
    yref = (t(t(t(sy1.ymin) + t(sy1.ymax)) / two) if p.yref is None else t(p.yref))
    xout = _eval(sx1, xref, yref, real) if p.xout is None else t(p.xout)
    yout = _eval(sy1, xref, yref, real) if p.yout is None else t(p.yout)
    xshift = t(xout - _eval(sx1, xref, yref, real)) if p.xshift is None else t(p.xshift)
    yshift = t(yout - _eval(sy1, xref, yref, real)) if p.yshift is None else t(p.yshift)
    sx1, sy1 = _xyshift(sx1, sy1, xshift, yshift, real)
    sx2 = sy2 = None
    n2, xc2, yc2 = _coefficients(rec, "surface2", real)
    if n2 > 0 and p.geometry in ("geometric", "distortion"):
        try:
            sx2 = gs.restore(xc2, real=real)
        except (gs.GsurfitError, IndexError, ValueError):
            sx2 = None
        try:
            sy2 = gs.restore(yc2, real=real)
        except (gs.GsurfitError, IndexError, ValueError):
            sy2 = None
    return Transform(sx1, sy1, sx2, sy2, real)


def forward(tr: Transform, x, y):
    """geo_do_transform."""
    t = _t(tr.real)
    xt = _eval(tr.sx1, x, y, tr.real)
    if tr.sx2 is not None:
        xt = t(xt + _eval(tr.sx2, x, y, tr.real))
    yt = _eval(tr.sy1, x, y, tr.real)
    if tr.sy2 is not None:
        yt = t(yt + _eval(tr.sy2, x, y, tr.real))
    return xt, yt


def _der(sf, x, y, nx, ny) -> float:
    return float(gs.derivative(sf, np.array([x]), np.array([y]), nx, ny)[0])


def _three(surfaces, x, y):
    a = _der(surfaces[0], x, y, 0, 0)
    b = _der(surfaces[0], x, y, 1, 0)
    c = _der(surfaces[0], x, y, 0, 1)
    for sf in surfaces[1:]:
        a = a + _der(sf, x, y, 0, 0)
        b = b + _der(sf, x, y, 1, 0)
        c = c + _der(sf, x, y, 0, 1)
    return a, b, c


class Inverse:
    """tr_init and tr_invert, the state carried from one point to the next."""

    def __init__(self, tr: Transform):
        self.usf = [tr.sx1] + ([tr.sx2] if tr.sx2 is not None else [])
        self.vsf = [tr.sy1] + ([tr.sy2] if tr.sy2 is not None else [])
        s = tr.sx1
        self.xmin, self.xmax = float(s.xmin), float(s.xmax)
        self.ymin, self.ymax = float(s.ymin), float(s.ymax)
        self.tol = abs(self.xmax - self.xmin) / 1e10
        x = (self.xmin + self.xmax) / 2
        y = (self.ymin + self.ymax) / 2
        self.der = [None, x, y, *self._at_u(x, y), *self._at_v(x, y)]

    def _at_u(self, x, y):
        return _three(self.usf, x, y)

    def _at_v(self, x, y):
        return _three(self.vsf, x, y)

    def __call__(self, u: float, v: float):
        der = self.der
        x = y = 0.0
        for i in range(1, MAX_ITERATE + 1):
            du = u - der[3]
            dv = v - der[6]
            dx = (der[8] * du - der[5] * dv) / (der[8] * der[4] - der[5] * der[7])
            dy = (dv - der[7] * dx) / der[8]
            # FUDGE is a real constant and i an integer: the quotient, and the
            # difference, are single precision.
            fudge = float(f32(f32(1.0) - f32(f32(FUDGE) / f32(i))))
            x = der[1] + fudge * dx
            y = der[2] + fudge * dy
            der[1] = max(self.xmin, min(self.xmax, x))
            der[2] = max(self.ymin, min(self.ymax, y))
            if abs(dx) < self.tol and abs(dy) < self.tol:
                break
            der[3], der[4], der[5] = self._at_u(der[1], der[2])
            der[6], der[7], der[8] = self._at_v(der[1], der[2])
        return x, y


def transform_text(text: str, tr: Transform, backward: bool, xcolumn: int, ycolumn: int,
                   xformat: str, yformat: str, min_sigdigits: int, name: str,
                   warn=None) -> str:
    """geo_transform_file: each line of a coordinate file, rewritten."""
    from . import liststr as L

    inverse = Inverse(tr) if backward else None
    out = []
    for nline, raw in enumerate(text.splitlines(keepends=True), start=1):
        stripped = raw.lstrip(" \t")
        if stripped.startswith("#") or stripped.strip("\n") == "":
            out.append(raw if raw.endswith("\n") else raw + "\n")
            continue
        line = L.detab(raw)
        if not line.endswith("\n"):
            line += "\n"
        pos = L.find_fields(line)
        nfields = len(pos) - 1
        if xcolumn > nfields or ycolumn > nfields:
            if warn:
                warn(f"Not enough fields in file {name} line {nline}")
            out.append(line)
            continue
        x, nsx = L.get_num(L.field(line, pos, xcolumn), not tr.real)
        if x is None:
            if warn:
                warn(f"Bad x value in file '{name}' at line {nline}:")
            out.append(line)
            continue
        y, nsy = L.get_num(L.field(line, pos, ycolumn), not tr.real)
        if y is None:
            if warn:
                warn(f"Bad y value in file '{name}' at line {nline}:")
            out.append(line)
            continue
        if backward:
            xt, yt = inverse(float(x), float(y))
        else:
            xt, yt = forward(tr, x, y)
        out.append(L.pack_line(line, pos, {xcolumn: (float(xt), xformat, nsx),
                                           ycolumn: (float(yt), yformat, nsy)},
                               min_sigdigits))
    return "".join(out)
