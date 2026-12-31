"""Sub-pixel shifts and correlation: StarFinder's image_shift, phase2d, shifted_templates,
centroider, correlation_coeff and correlate_max.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import arrays, idl
from .idl import F4


@dataclass
class ShiftData:
    """What IMAGE_SHIFT keeps between calls on the same image (its Data argument)."""

    interp: str
    image: np.ndarray | None = None
    x: np.ndarray | None = None
    y: np.ndarray | None = None
    lo: tuple = (0, 0)
    up: tuple = (0, 0)
    image_ft: np.ndarray | None = None
    extsiz: tuple = (0, 0)


def _interp_code(interp_type):
    t = (interp_type or "I")[:1].upper()
    return t if t in ("F", "S", "I", "B") else "I"


def image_shift(image, x_shift, y_shift, interp_type="I", data: list | None = None):
    """IMAGE_SHIFT: Image moved by a fraction of a pixel, by cubic convolution (I, the
    default: INTERPOLATE with CUBIC=-0.5), bilinear (B) or Fourier (F) interpolation, in an
    array one pixel larger on each side so that what comes in is zero.

    `data` is IDL's Data argument: a one-element list holding the ShiftData kept for the next
    call on the same image (None to keep nothing)."""
    if x_shift == 0 and y_shift == 0:
        return image
    kept = data[0] if data else None
    if kept is None:
        interp = _interp_code(interp_type)
        if interp == "S":
            raise NotImplementedError("spline interpolation (INTERP_TYPE='S') is not ported")
        sx, sy = arrays.dims(image)
        imag, offset = arrays.extend_array(image, sx + 2, sy + 2)
        extsiz = (sx + 2, sy + 2)
        if interp == "F":
            imag, add = arrays.extend_array(imag, pow2=True)
            extsiz = (imag.shape[1], imag.shape[0])
            offset = [offset[0] + add[0], offset[1] + add[1]]
        lo = (offset[0], offset[1])
        up = (lo[0] + sx - 1, lo[1] + sy - 1)
        if interp == "F":
            kept = ShiftData("F", image_ft=_fft(imag), extsiz=extsiz, lo=lo, up=up)
        else:
            kept = ShiftData(interp, image=imag, x=idl.findgen(extsiz[0]),
                             y=idl.findgen(extsiz[1]), lo=lo, up=up)
        if data is not None:
            if data:
                data[0] = kept
            else:
                data.append(kept)
    if kept.interp == "F":
        phi = phase2d(x_shift, y_shift, kept.extsiz[0], kept.extsiz[1])
        imag = _fft(kept.image_ft * phi, inverse=True).real.astype(F4)
    elif kept.interp == "I":
        imag = idl.interpolate_grid(kept.image, kept.x - x_shift, kept.y - y_shift,
                                    cubic=-0.5, missing=0.0)
    else:
        imag = idl.interpolate_grid(kept.image, kept.x - x_shift, kept.y - y_shift,
                                    missing=0.0)
    return imag[kept.lo[1]:kept.up[1] + 1, kept.lo[0]:kept.up[0] + 1]


def _fft(a, inverse=False):
    """IDL's FFT: the forward transform divided by the number of points, the inverse not;
    single precision for single input. (numpy works in double and the result is rounded
    to single: FFTW's own single-precision rounding is not reproduced.)"""
    a = np.asarray(a)
    single = a.dtype in (np.float32, np.complex64)
    size = a.shape[-2] * a.shape[-1]                 # a stack: each image by itself
    out = np.fft.ifft2(a) * size if inverse else np.fft.fft2(a) / size
    return out.astype(np.complex64) if single else out


def phase2d(x, y, sx, sy):
    """PHASE2D: exp(-i 2 pi (u x / sx + v y / sy)) on IDL's frequency grid."""
    pi = F4(np.pi)
    arg = arrays.frequency(sx) * F4(2) * pi / F4(sx)
    arg_u = arg * x
    if sy != sx:
        arg = arrays.frequency(sy) * F4(2) * pi / F4(sy)
    arg_v = arg * y
    u = (np.cos(arg_u) - 1j * np.sin(arg_u)).astype(np.complex64)
    v = (np.cos(arg_v) - 1j * np.sin(arg_v)).astype(np.complex64)
    return idl.outer(u, v)


def shifted_templates(template, magfac, edge=0, interp_type="I"):
    """SHIFTED_TEMPLATES: Template moved by every fraction 1/mag of a pixel up to half a
    pixel each way -> (stack (n, sy, sx), dx, dy), the edge pixels cut."""
    mag = max(idl.iround(magfac), 1)
    nshift = mag + 1 - mag % 2
    one = np.ones(nshift, dtype=np.int16)
    steps = (idl.findgen(nshift) - F4(nshift // 2)) / F4(mag)
    dx = idl.outer(steps, one).reshape(-1)
    dy = idl.outer(one, steps).reshape(-1)
    sx, sy = arrays.dims(template)
    s = (sx - 2 * edge, sy - 2 * edge)
    stack = np.zeros((nshift * nshift, s[1], s[0]), dtype=template.dtype)
    aux: list = []          # IDL's `aux`: set by the first shift that is not zero, then used
    for n in range(nshift * nshift):
        t = image_shift(template, dx[n], dy[n], interp_type, aux)
        stack[n] = t[edge:edge + s[1], edge:edge + s[0]]
    return stack, dx, dy


def correlation_coeff(pattern, template, exclude=None):
    """CORRELATION_COEFF: the linear correlation of the two arrays, the subscripts in
    EXCLUDE left out."""
    p = np.asarray(pattern).ravel()
    t = np.asarray(template).ravel()
    n = p.size
    s = np.arange(n)
    if exclude is not None and np.size(exclude):
        ex = np.atleast_1d(exclude)
        e = ex[(ex >= 0) & (ex <= n - 1)]
        if e.size:
            keep = np.ones(n, bool)
            keep[e] = False
            s = s[keep]
            n = s.size
    if n == 0:
        return F4(0)
    p = p[s]
    p = p - idl.mean(p)
    t = t[s]
    t = t - idl.mean(t)
    return F4(idl.total(p * t) / np.sqrt(idl.total(p * p) * idl.total(t * t)))


def correlate_max(image, template, x_i, y_i, search_box, xt=None, yt=None, x_bad=None,
                  y_bad=None, templates=None, dx=None, dy=None):
    """CORRELATE_MAX: where in a search box Template correlates best with Image, refined by
    the sub-pixel shifted TEMPLATES when given -> (max_correl, x, y)."""
    lo = (0, 0)
    up = (image.shape[1] - 1, image.shape[0] - 1)
    min_size = 3
    h = idl.iround(max(search_box, 1)) // 2
    nshift = (2 * h + 1) ** 2
    xs = np.zeros(nshift, np.int64)
    ys = np.zeros(nshift, np.int64)
    correl = np.zeros(nshift, F4)
    xi, yi = idl.iround(x_i), idl.iround(y_i)
    if xt is None or yt is None:
        xt, yt = template.shape[1] // 2, template.shape[0] // 2
    else:
        xt, yt = idl.iround(xt), idl.iround(yt)
    n = 0
    for j in range(-h, h + 1):
        for i in range(-h, h + 1):
            xs[n] = min(max(xi + j, lo[0]), up[0])
            ys[n] = min(max(yi + i, lo[1]), up[1])
            ima, tem, lxi, uxi, lyi, uyi, *_ = arrays.extract_overlap(
                image, template, [xs[n], ys[n]], [xt, yt])
            sx, sy = uxi - lxi + 1, uyi - lyi + 1
            if min(sx, sy) >= min_size:
                wb = None
                if x_bad is not None and y_bad is not None:
                    inside = ((x_bad >= lxi) & (x_bad <= uxi) & (y_bad >= lyi)
                              & (y_bad <= uyi))
                    if inside.any():
                        wb = arrays.coord_to_subs(x_bad[inside] - lxi, y_bad[inside] - lyi, sx)
                correl[n] = correlation_coeff(ima, tem, exclude=wb)
            n += 1
    w = int(np.argmax(correl))
    best, x_opt, y_opt = correl[w], int(xs[w]), int(ys[w])
    if templates is not None and dx is not None and dy is not None and np.ndim(templates) == 3:
        k = templates.shape[0]
        xx = x_opt + dx
        yy = y_opt + dy
        cc = np.zeros(k, F4)
        for m in range(k):
            cc[m], _, _ = correlate_max(image, templates[m], x_opt, y_opt, 1, xt=xt, yt=yt,
                                        x_bad=x_bad, y_bad=y_bad)
        w = int(np.argmax(cc))
        best, x_opt, y_opt = cc[w], xx[w], yy[w]
    return best, x_opt, y_opt


def centroider(image, xc=None, yc=None, box=None, tol=0.05, maxit=20, interp_type="I"):
    """CENTROIDER: Image moved by fractions of a pixel until its centroid in a box sits on
    the pixel (xc, yc) (the maximum by default) -> (image, xshift, yshift); the image
    unchanged and no shift when it does not converge in maxit."""
    if xc is None or yc is None:
        x, y = arrays.get_max(image)
    else:
        x, y = xc, yc
    x, y = idl.iround(x), idl.iround(y)
    b = arrays.fwhm(image, x=x, y=y) if box is None else box
    b = np.atleast_1d(idl.iround(b))
    if b.size == 1:
        b = np.array([b[0], b[0]])
    b = np.minimum(b, arrays.dims(image))
    b = b + 1 - b % 2
    b = np.maximum(b, 3)
    imag = image
    it = 0
    xs = F4(0)
    ys = F4(0)
    kept: list = []
    while True:
        it += 1
        box_, lx, _, ly, _ = arrays.sub_array(imag, b[0], b[1], reference=[x, y])
        c = arrays.centroid(box_)
        dx = F4(x - lx) - c[0]
        dy = F4(y - ly) - c[1]
        xs = F4(xs + dx)
        ys = F4(ys + dy)
        imag = image_shift(imag, xs, ys, interp_type, kept)
        conv = abs(dx) < tol and abs(dy) < tol
        if conv or it == maxit:
            break
    if it == maxit and not conv:
        return image, F4(0), F4(0)
    return imag, xs, ys
