"""lscombine: long-slit frames resampled onto one grid of slit position and wavelength.

From noao/twodspec/longslit/lscombine/t_lscombine.x (lsc_transform), IRAF 2.18: the output's
grid from the frames' own linear world systems and what the user gives, all in real, and each
frame put on it by transform's code (core/transform.py), its counts kept. What combines them
is imcombine's (tasks/lscombine.py).

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import dq
from . import transform as tr

f32 = np.float32
MAX_REAL = f32(0.99e37)
#: What a pixel no frame reaches holds until it is left out (transform's blank).
OUTSIDE = -MAX_REAL


@dataclass
class Axis:
    """One axis of one frame: the world at its first and last pixel, and the step."""
    w1: f32
    w2: f32
    dw: f32
    n: int


def axes(ct: tr.ImageWcs) -> tuple[Axis, Axis]:
    first, last = ct.world(1.0, 1.0), ct.world(float(ct.nx), float(ct.ny))
    out = []
    for w1, w2, n in zip(first, last, (ct.nx, ct.ny), strict=True):
        out.append(Axis(w1, w2, f32(f32(w2 - w1) / f32(max(n - 1, 1))), n))
    return out[0], out[1]


def common(these: list[Axis], w1=None, w2=None, dw=None, nw=None) -> Axis:
    """The output's axis: from the smallest coordinate of any frame to the largest, in the
    finest step of any -- whatever of it is not given."""
    down = dw is not None and dw <= 0
    low = [a.w1 if a.dw > 0 else a.w2 for a in these]
    high = [a.w2 if a.dw > 0 else a.w1 for a in these]
    a1 = f32(w1) if w1 is not None else (max(high) if down else min(low))
    a2 = f32(w2) if w2 is not None else (min(low) if down else max(high))
    step = f32(dw) if dw is not None else min(abs(a.dw) for a in these)
    if f32(f32(a2 - a1) / step) < 0:
        step = f32(-step)

    def count() -> int:
        return int(f32(f32(f32(a2 - a1) / step) + f32(0.5))) + 1

    n = count() if nw is None else int(nw)
    if dw is None:
        step = f32(f32(a2 - a1) / f32(max(n - 1, 1)))
    elif w2 is None:
        a2 = f32(a1 + f32(f32(n - 1) * step))
    elif w1 is None:
        a1 = f32(a2 - f32(f32(n - 1) * step))
    else:
        n = count()
        a2 = f32(a1 + f32(f32(n - 1) * step))
    return Axis(a1, a2, step, n)


def moves(these: list[Axis], out: Axis) -> bool:
    """Whether any frame is off the output's grid; if one is, all are resampled."""
    return any(a.w1 != out.w1 or a.w2 != out.w2 or a.dw != out.dw for a in these)


@dataclass
class Resampled:
    data: np.ndarray                #: OUTSIDE where the frame does not reach
    reaches: np.ndarray
    header: object
    var: np.ndarray | None
    quality: np.ndarray
    mask: np.ndarray | None


def _flag(mask, setup, interp: str) -> np.ndarray:
    """transform's mask: above a tenth of a bad pixel is bad, and so is off the frame."""
    _, out = tr.transform(np.zeros(mask.shape, f32), setup, interp, False, None, mask, True)
    return out > 0


def resample(data, header, var, quality, mask, ct: tr.ImageWcs, x: Axis, y: Axis,
             interp: str) -> Resampled:
    """One frame on the output's grid, its counts kept (transform's flux), with its variance,
    DQ and mask. The variance is interpolated as the data are smoothed, linearly, and takes
    the square of the area; what one input pixel gives two output ones is not followed."""
    wanted = tr.Output(x.w1, x.w2, x.dw, x.n, False, y.w1, y.w2, y.dw, y.n, False)
    setup = tr.setup_wcs(ct, wanted, True)
    out, _ = tr.transform(data, setup, interp, True, float(OUTSIDE))
    reaches = out != OUTSIDE
    if var is not None:
        area, _ = tr.transform(np.ones(data.shape, f32), setup, "linear", True, None)
        spread, _ = tr.transform(np.asarray(var, f32), setup, "linear", False, None)
        var = np.where(reaches, spread.astype(float) * area.astype(float) ** 2, 0.0)
    flags = np.zeros(out.shape, dq.DTYPE)
    for bit in (1 << k for k in range(16)):
        plane = (np.asarray(quality) & bit) != 0
        if plane.any():
            flags[_flag(plane.astype(np.int32), setup, interp) & reaches] |= bit
    flags[~reaches] = dq.NO_DATA
    header = header.copy()
    for key in tr.OLD_WCS:
        header.remove(key, ignore_missing=True, remove_all=True)
    header.update(tr.wcs_cards(setup, None))
    return Resampled(out, reaches, header, var, flags,
                     None if mask is None else _flag(mask, setup, interp).astype(np.int32))
