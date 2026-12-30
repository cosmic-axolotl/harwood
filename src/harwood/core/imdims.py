"""IRAF's images.imutil.imslice and imstack: the world system of an image that loses an axis
or gains one.

From images/imutil/src (t_imslice.x, t_imstack.x) of iraf-community 2.18. An axis that is
cut stays in the world system -- a plane of a cube still knows its wavelength -- and WAXMAP
says which axes of the world system the image still has.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import numpy as np

from . import imwcs, pixels
from .wcsedit import mw_open, newsystem, ssystem


def load(spec):
    """An image, its variance (None: unknown), its DQ, its header with NAXIS, and its world
    system, with the axes a section drops marked in it as cut."""
    from . import dq, images, mef

    if not spec.section:
        data, header, var, quality = mef.load(spec)
        _sized(header, data.ndim)
        return data, header, var, quality, imwcs.loadim(header)
    data, header = images.read(spec, keep_axes=True)
    whole = images.read_header(images.ImageSpec(spec.path, spec.extension))
    shape = tuple(int(whole[f"NAXIS{k}"]) for k in range(int(whole["NAXIS"]), 0, -1))
    cut = [k for k, s in enumerate(reversed(pixels.parse_section(spec.section, shape)), 1)
           if isinstance(s, int)]
    first = {k: g[0] - 1 for k, g in enumerate(pixels.section_geometry(
        pixels.parse_section(spec.section, shape), shape), 1)}
    _sized(header, data.ndim)
    mw = imwcs.loadim(header)
    for axis in reversed(cut):
        drop(mw, axis, first[axis])
        data = np.squeeze(data, data.ndim - axis)
    header["NAXIS"] = data.ndim
    return data, header, None, dq.empty(data.shape), mw


def _sized(header, naxis: int) -> None:
    """NAXIS, which the world system is read with, and none of the sizes."""
    for key in [k for k in header if k.startswith("NAXIS")]:
        del header[key]
    header.insert(0, ("NAXIS", naxis))


def _axes(mw) -> list:
    return list(mw.axmap or [(k, 0) for k in range(1, mw.ndim + 1)])


def _set(mw, axes) -> None:
    mw.axmap = axes if any(a != k for k, (a, _) in enumerate(axes, 1)) else None


def drop(mw, axis: int, value: int) -> None:
    """The image's axis `axis` is cut at pixel value + 1; the ones after it move down."""
    _set(mw, [(a, v) if a < axis else (a - 1, v) if a > axis else (0, value)
              for a, v in _axes(mw)])


def cut(mw, axis: int, element: int) -> None:
    """The world system of the element-th slice (from 1) along the image's `axis`."""
    for k, (a, _) in enumerate(_axes(mw)):
        if a == axis:
            mw.ltv[k] = mw.ltv[k] - (element - 1)
    drop(mw, axis, element - 1)


def grown(mw, ndim: int):
    """The world system of a stack of `ndim` axes, from that of its first image: the axis
    that had been cut last comes back, or a new linear one is added."""
    axes = _axes(mw)
    pdim, top, last = mw.ndim, 0, 0
    for k, (a, _) in enumerate(axes, 1):
        if a > top:
            top, last = a, k
    if last < pdim:
        axes[pdim - 1] = (top + 1, 0)
        _set(mw, axes)
        return mw
    new, old = mw_open(pdim + 1), mw.wcs
    name = old.gwattrs(0, "system") or old.name
    if len(mw.systems) > 2:
        newsystem(new, name, pdim + 1)
    else:                                   # no world system: the physical one
        ssystem(new, name)

    def bigger(matrix):
        out = np.eye(pdim + 1)
        if matrix is not None:
            out[:pdim, :pdim] = matrix
        return out

    def longer(vector):
        return np.append(np.zeros(pdim) if vector is None else vector, 0.0)

    new.ltm, new.ltv = bigger(mw.ltm), longer(mw.ltv)
    wp = new.wcs
    wp.r, wp.w, wp.cd = longer(old.r), longer(old.w), bigger(old.cd)
    for axis in range(1, pdim + 1):
        wp.swtype([axis], old.gwattrs(axis, "wtype") or "linear")
        for number, attribute, value in list(old.attrs):
            if number == axis:
                wp.swattrs(axis, attribute, value)
    wp.swtype([pdim + 1], "linear")
    _set(new, [*axes, (ndim, 0)])
    return new
