"""convolve, gauss, gradient and laplace without the tasks: images/imfilter/src/convolve.x,
xyconvolve.x, radcnv.x and the kernels of t_gauss.x, t_gradient.x and t_laplace.x, as IRAF
2.18 runs them.

* The kernel is not turned round: its first element multiplies the pixel at the lower left.
  With a kernel that is not symmetric this is a correlation, not a convolution.
* Sums are in single precision and in IRAF's order. A symmetric kernel (`radsym`) adds the
  pixels it weighs alike before weighing them, and only the first half of it is read.
* A bilinear kernel is a row and a column: each line by the row, then each column by the
  column.
* An even side reaches one pixel further to the left, or below.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import median
from .jit import jit

f32 = np.float32
RADIAN = f32(57.295779513082320877)
ROOT2 = f32(1.41421356237309504880)


class ConvolveError(ValueError):
    """What IRAF's convolutions stop on, in its words."""


def near(a: float, b: float) -> bool:
    from .scombine import fp_equalr

    return fp_equalr(float(f32(a)), float(f32(b)))


# ------------------------------------------------------------- the kernels

def decode(text: str, delimiter: str = ";") -> np.ndarray:
    """cnv_decode_kernel: numbers apart by blanks or commas, rows by the delimiter."""
    rows, row = [], []
    number = ""
    for ch in text + " ":
        if ch == delimiter or ch.isspace() or ch == ",":
            if number:
                try:
                    row.append(float(number))
                except ValueError:
                    raise ConvolveError(f"Invalid kernel: '{number}' is not a number"
                                        ) from None
                number = ""
            if ch == delimiter:
                rows.append(row)
                row = []
        else:
            number += ch
    if row:
        rows.append(row)
    if not any(rows):
        raise ConvolveError("Invalid kernel: it has no numbers")
    if len({len(r) for r in rows}) != 1:
        raise ConvolveError("Kernel rows are different lengths.")
    return np.array(rows, f32)


def read_kernel(name: str, delimiter: str = ";") -> np.ndarray:
    """cnv_kernel: a text file, whose last row is the kernel's first, or the numbers."""
    try:
        is_file = Path(name).is_file()
    except (OSError, ValueError):
        is_file = False
    if is_file:
        return decode(Path(name).read_text(encoding="utf-8"), delimiter)[::-1].copy()
    return decode(name, delimiter)


def ellipse(sigma: float, ratio: float, theta: float, nsigma: float = 1.0):
    """cnv_ell_gauss and med_ell_gauss: a x**2 + b x y + c y**2, its level, and the odd size
    of the image that holds it."""
    if sigma <= 0:
        return f32(0), f32(0), f32(0), f32(0), 0, 0
    sigma, ratio, theta, nsigma = f32(sigma), f32(ratio), f32(theta), f32(nsigma)
    one, two, four = f32(1), f32(2), f32(4)
    sx2, sy2 = f32(sigma * sigma), f32((ratio * sigma) * (ratio * sigma))
    cost = f32(math.cos(float(f32(theta / RADIAN))))
    sint = f32(math.sin(float(f32(theta / RADIAN))))
    f = f32(nsigma * nsigma / two)
    if near(ratio, 0.0):
        a = b = c = f32(0)
        if near(theta, 90.0):
            c = one / sx2
        else:
            a = one / sx2
        reach = float(two * sigma * nsigma)
        nx, ny = int(reach * abs(float(cost)) + 1.0), int(reach * abs(float(sint)) + 1.0)
    else:
        a = cost * cost / sx2 + sint * sint / sy2
        b = two * (one / sx2 - one / sy2) * cost * sint
        c = sint * sint / sx2 + cost * cost / sy2
        disc = b * b - four * a * c
        nx = int(2.0 * math.sqrt(float(f32(-8) * c * f / disc)) + 1.0)
        ny = int(2.0 * math.sqrt(float(f32(-8) * a * f / disc)) + 1.0)
    return a, b, c, f, nx + (nx % 2 == 0), ny + (ny % 2 == 0)


def _quadratic(a, b, c, nx: int, ny: int) -> np.ndarray:
    y, x = np.mgrid[:ny, :nx]
    x, y = (x - nx // 2).astype(f32), (y - ny // 2).astype(f32)
    return f32(0.5) * (a * (x * x) + c * (y * y) + b * x * y)


def gauss_kernel(sigma: float, ratio: float, theta: float, nsigma: float) -> np.ndarray:
    """cnv_gauss_kernel: the Gaussian out to nsigma, its sum 1."""
    a, b, c, f, nx, ny = ellipse(sigma, ratio, theta, nsigma)
    z = _quadratic(a, b, c, nx, ny)
    kernel = np.where(z <= f, np.exp(-z.astype(np.float64)).astype(f32), f32(0))
    norm = f32(0)
    for value in kernel.ravel():
        norm = norm + value
    return kernel / norm if not near(norm, 0.0) else kernel


def ring(inner: float, outer: float, ratio: float = 1.0, theta: float = 0.0) -> np.ndarray:
    """med_mkring: the pixels of an elliptical ring, True in a small image of them."""
    a1, b1, c1, f1, _, _ = ellipse(inner, ratio, theta)
    a2, b2, c2, f2, nx, ny = ellipse(outer, ratio, theta)
    return (_quadratic(a1, b1, c1, nx, ny) >= f1) & (_quadratic(a2, b2, c2, nx, ny) <= f2)


def gradient_kernel(angle: int, ndim: int = 2) -> np.ndarray:
    """cnv_gradient_kernel. Rows from the lowest line up."""
    one = f32(1)
    if ndim == 1:
        if angle not in (0, 180):
            raise ConvolveError("Cannot compute 2D gradient")
        half = one / f32(2)
        row = [-half, f32(0), half]
        return np.array([row if angle == 0 else row[::-1]], f32)
    if angle in (0, 90, 180, 270):
        norm = f32(4) + f32(2) * ROOT2
        p, q = one / norm, ROOT2 / norm
        kernel = np.array([[-p, 0, p], [-q, 0, q], [-p, 0, p]], f32)
        if angle in (90, 270):
            kernel = kernel.T.copy()
        return -kernel + f32(0) if angle in (180, 270) else kernel
    norm = f32(2) * ROOT2 + one
    p, q = one / (f32(2) * ROOT2 * norm), one / norm
    kernel = np.array([[-p, -q, 0], [-q, 0, q], [0, q, p]], f32)
    if angle in (135, 315):
        kernel = kernel[:, ::-1].copy()
    return -kernel + f32(0) if angle in (225, 315) else kernel


def laplace_kernel(kind: str, ndim: int = 2) -> np.ndarray:
    """cnv_laplace_kernel. In one dimension its sign is the opposite, as in IRAF."""
    if ndim == 1:
        return np.array([[-1, 2, -1]], f32)
    one, two = f32(1), f32(2)
    corner, side, centre = {
        "xycentral": (f32(0), one, f32(-4)),
        "diagonals": (one / ROOT2, f32(0), f32(-4) / ROOT2),
        "xyall": (two / f32(3), f32(-1) / f32(3), f32(-4) / f32(3)),
        "xydiagonals": (one / (ROOT2 * two), f32(0.5), f32(-2) - ROOT2)}[kind]
    edge = [corner, side, corner]
    return np.array([edge, [side, centre, side], edge], f32)


def symmetric(kernel: np.ndarray) -> bool:
    """Whether radsym may be used: the same turned left to right and upside down."""
    return bool((kernel == kernel[:, ::-1]).all() and (kernel == kernel[::-1]).all())


# --------------------------------------------------------- the convolution

@jit
def _row(line, out, kernel, radsym):
    """acnvr, or cnv_radcnvr: the kernel along a line, added to out."""
    size = len(kernel)
    half = size // 2
    for i in range(len(out)):
        total = out[i]
        if radsym:
            for j in range(half):
                total = total + kernel[j] * (line[i + j] + line[i + size - 1 - j])
            if size % 2 == 1:
                total = total + kernel[half] * line[i + half]
        else:
            for j in range(size):
                total = total + kernel[j] * line[i + j]
        out[i] = total


@jit
def _full(ext, nlines, ncols, kernel, radsym):
    nyk, nxk = kernel.shape
    width = ncols + nxk - 1
    out = np.zeros((nlines, ncols), np.float32)
    for n in range(nlines):
        if radsym:
            for i in range(nyk // 2):
                both = ext[n + i, :width] + ext[n + nyk - 1 - i, :width]
                _row(both, out[n], kernel[i], True)
            if nyk % 2 == 1:
                _row(ext[n + nyk // 2, :width], out[n], kernel[nyk // 2], True)
        else:
            for i in range(nyk):
                _row(ext[n + i, :width], out[n], kernel[i], False)
    return out


@jit
def _separate(ext, nlines, ncols, xkernel, ykernel, radsym):
    nyk = len(ykernel)
    rows = np.zeros((nlines + nyk - 1, ncols), np.float32)
    for n in range(rows.shape[0]):
        _row(ext[n], rows[n], xkernel, radsym)
    out = np.zeros((nlines, ncols), np.float32)
    for n in range(nlines):
        if radsym:
            for i in range(nyk // 2):
                for c in range(ncols):
                    out[n, c] = out[n, c] + ykernel[i] * (rows[n + i, c]
                                                          + rows[n + nyk - 1 - i, c])
            if nyk % 2 == 1:
                for c in range(ncols):
                    out[n, c] = out[n, c] + ykernel[nyk // 2] * rows[n + nyk // 2, c]
        else:
            for i in range(nyk):
                for c in range(ncols):
                    out[n, c] = out[n, c] + ykernel[i] * rows[n + i, c]
    return out


def convolve(image, kernel, ykernel=None, radsym: bool = False, boundary: str = "nearest",
             constant: float = 0.0, section=None) -> np.ndarray:
    """cnv_convolve of an image (read as reals) or a section of it, or cnv_xyconvolve when
    there is a ykernel; `constant` already in the image's pixel type."""
    image = np.asarray(image, f32)
    if image.ndim > 2:
        raise ConvolveError("Image dimension > 2.")
    kernel = np.ascontiguousarray(kernel, f32)
    column = None if ykernel is None else np.ascontiguousarray(ykernel, f32).ravel()
    nxk = kernel.shape[-1]
    nyk = kernel.shape[0] if column is None else len(column)
    if image.ndim == 1 and nyk > 1:
        raise ConvolveError("Kernel dimension higher than image dimension.")
    try:
        ext, ny, nx = median.extended(image, section, nxk + (nxk % 2 == 0),
                                      nyk + (nyk % 2 == 0), boundary, constant)
    except median.MedianError as error:
        raise ConvolveError(str(error)) from None
    ext = np.ascontiguousarray(ext)
    if column is None:
        out = _full(ext, ny, nx, kernel, radsym)
    else:
        out = _separate(ext, ny, nx, kernel.ravel(), column, radsym)
    return out[0] if image.ndim == 1 else out


def gauss_kernels(sigma: float, ratio: float, theta: float, nsigma: float, bilinear: bool,
                  ndim: int = 2):
    """t_gauss's choice: the kernel, the column or None, and whether it is symmetric."""
    if ndim == 1:
        return gauss_kernel(sigma, 0.0, 0.0, nsigma), None, True
    ratio, theta = f32(ratio), f32(theta)
    flat = near(ratio, 0.0)
    upright = near(theta, 90.0)
    aligned = near(theta, 0.0) or upright or near(theta, 180.0)
    round_ = ratio >= 1
    if bilinear and not flat and (aligned or round_):
        minor = f32(1) * f32(sigma) if round_ else ratio * f32(sigma)
        x, y = (minor, sigma) if upright and not round_ else (sigma, minor)
        return (gauss_kernel(x, 0.0, 0.0, nsigma), gauss_kernel(y, 0.0, 90.0, nsigma), True)
    return gauss_kernel(sigma, ratio, theta, nsigma), None, flat or aligned or bool(round_)
