"""rmedian, rmode, frmedian and frmode without the tasks: images/imfilter/src/rmedian.x,
rmode.x, frmedian.x and frmode.x, as IRAF 2.18 runs them.

The pixels of an elliptical ring around each pixel, the ones outside zloreject..zhireject
left out; their median, the lower of the two middle ones when they are even, or their mode,
3 x median - 2 x mean. The fast ones do it on the pixels digitized as fmedian's are.
"""

from __future__ import annotations

import numpy as np

from . import fmedian, median
from .convolve import ring
from .jit import jit

f32 = np.float32


class RingError(ValueError):
    """What IRAF's ring filters stop on, in its words."""


@jit
def _rings(ext, dx, dy, nlines, ncols, low, high, modal):
    out = np.empty((nlines, ncols), np.float32)
    work = np.empty(len(dx), ext.dtype)
    two, three = np.float32(2), np.float32(3)
    for n in range(nlines):
        for c in range(ncols):
            count = below = above = 0
            total = np.float32(0)
            for k in range(len(dx)):
                v = ext[n + dy[k], c + dx[k]]
                if v < low:
                    below += 1
                elif v > high:
                    above += 1
                else:
                    work[count] = v
                    count += 1
                    total = total + np.float32(v)
            if count > 0:
                at = (count + 1) // 2 - 1
                value = np.float32(np.partition(work[:count], at)[at])
                if modal:
                    value = three * value - two * total / np.float32(count)
                out[n, c] = value
            elif below < above:
                out[n, c] = np.float32(high)
            else:
                out[n, c] = np.float32(low)
    return out


def kernel_of(inner: float, outer: float, ratio: float, theta: float, ndim: int):
    kernel = ring(inner, outer, ratio, theta) if ndim > 1 else ring(inner, outer, 0.0, 0.0)
    if not kernel.any():
        raise RingError(f"no pixels between {inner:g} and {outer:g}")
    return kernel


def _extended(image, section, kernel, boundary: str, constant: float):
    if image.ndim > 2:
        raise RingError("Cannot median filter a greater than 2D image.")
    try:
        return median.extended(image, section, kernel.shape[1], kernel.shape[0], boundary,
                               constant)
    except median.MedianError as error:
        raise RingError(str(error)) from None


def filter2d(image, kernel, modal: bool = False, zlo: float | None = None,
             zhi: float | None = None, boundary: str = "nearest", constant: float = 0.0,
             section=None) -> np.ndarray:
    """rmedian, or rmode, of an image read as reals or of a section of it."""
    image = np.asarray(image, f32)
    ext, ny, nx = _extended(image, section, kernel, boundary, constant)
    dy, dx = np.nonzero(kernel)
    low = f32(-median.MAX_REAL if zlo is None else zlo)
    high = f32(median.MAX_REAL if zhi is None else zhi)
    out = _rings(np.ascontiguousarray(ext), dx, dy, ny, nx, low, high, modal)
    return out[0] if image.ndim == 1 else out


def fast2d(image, kernel, modal: bool = False, header=None, hmin: int = -32768,
           hmax: int = 32767, zmin: float | None = None, zmax: float | None = None,
           zloreject: float | None = None, zhireject: float | None = None, unmap: bool = True,
           boundary: str = "nearest", constant: float = 0.0, section=None,
           integer: bool = False) -> tuple[np.ndarray, float, float]:
    """frmedian, or frmode: the output, and the zmin and zmax it used."""
    image = np.asarray(image, f32)
    ext, ny, nx = _extended(image, section, kernel, boundary, constant)
    try:
        scale = fmedian.scaling(image, header, kernel.shape[1], kernel.shape[0], hmin, hmax,
                                zmin, zmax, zloreject, zhireject, boundary, constant, section)
    except fmedian.FmedianError as error:
        raise RingError(str(error)) from None
    low, high, mapped, hlo, hhi = scale
    data = np.ascontiguousarray(fmedian.digitize(ext, mapped, integer, low, high, hmin, hmax))
    dy, dx = np.nonzero(kernel)
    out = _rings(data, dx, dy, ny, nx, hlo, hhi, modal)
    if unmap and mapped:
        out = fmedian.amapr(out, float(hmin), float(hmax), low, high)
    out = out.astype(f32)
    return (out[0] if image.ndim == 1 else out), low, high
