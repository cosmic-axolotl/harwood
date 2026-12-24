"""IRAF's math/surfit: a surface fitted to an image line by line, in single precision.

Not gsurfit (core/gsurfit.py), which takes scattered points: here the points are pixels.
Each line is fitted in x, and then each of those coefficients is fitted in y, so that the
normal equations never grow past the order of one axis. Chebyshev and Legendre
polynomials, with cross terms or without them, and cubic and linear splines, normalized
over 0 to ncols + 1 and 0 to nlines + 1.

From iraf-community 2.18, math/surfit; every sum in IRAF's order. See
LICENSES/IRAF-COPYRIGHT. One thing is not IRAF's: isvector evaluates a Legendre surface
of order 1 in y as if its coefficients were Chebyshev's, which from the third x term on
is another curve; here they are Legendre's, as iseval has them.
"""

from __future__ import annotations

import numpy as np

from . import advice
from .jit import jit

f32 = np.float32
LEGENDRE, CHEBYSHEV, SPLINE3, SPLINE1 = "legendre", "chebyshev", "spline3", "spline1"
FUNCTIONS = (LEGENDRE, CHEBYSHEV, SPLINE3, SPLINE1)
_SPLINE = {SPLINE3: 4, SPLINE1: 2}
OK, SINGULAR, NO_DEG_FREEDOM = 0, 1, 2
EPSILON = f32(1.192e-7)


# ------------------------------------------------------------------ the bases


def _legendre_terms(k: int) -> tuple:
    ri = f32(k)
    return ((f32(2) * ri - f32(3)) / (ri - f32(1)), -(ri - f32(2)) / (ri - f32(1)))


def basis(kind: str, x: np.ndarray, order: int, pieces: int, k1, k2):
    """sf_bcheb, sf_bleg, sf_bspline3 or sf_bspline1: the functions at each x, one a row,
    and the first coefficient each x has to do with."""
    x = np.asarray(x, f32)
    out = np.ones((order, x.size), f32)
    left = np.zeros(x.size, np.int64)
    xnorm = ((x + f32(k1)) * f32(k2)).astype(f32)
    if kind in _SPLINE:
        left = np.minimum(xnorm.astype(np.int64), pieces)
        s = xnorm - left.astype(f32)
        t = f32(1) - s
        if kind == SPLINE1:
            out[0], out[1] = t, s
        else:
            one, three = f32(1), f32(3)
            out[0] = t * t * t
            out[1] = one + t * (three + t * (three - three * t))
            out[2] = one + s * (three + s * (three - three * s))
            out[3] = s * s * s
        return out, left
    if order > 1:
        out[1] = xnorm
    for k in range(3, order + 1):
        product = out[1] * out[k - 2]
        if kind == CHEBYSHEV:
            out[k - 1] = product * f32(2) - out[k - 3]
        else:
            a, b = _legendre_terms(k)
            out[k - 1] = product * a + out[k - 3] * b
    return out, left


def _point_basis(kind: str, x: np.ndarray, order: int, pieces: int, k1, k2):
    """sf_b1cheb and sf_b1leg, which round in another order than the vector ones."""
    if kind in _SPLINE:
        return basis(kind, x, order, pieces, k1, k2)
    x = np.asarray(x, f32)
    out = np.ones((order, x.size), f32)
    xnorm = ((x + f32(k1)) * f32(k2)).astype(f32)
    if order > 1:
        out[1] = xnorm
    for i in range(3, order + 1):
        ri = f32(i)
        if kind == CHEBYSHEV:
            out[i - 1] = f32(2) * xnorm * out[i - 2] - out[i - 3]
        else:
            out[i - 1] = ((f32(2) * ri - f32(3)) * xnorm * out[i - 2]
                          - (ri - f32(2)) * out[i - 3]) / (ri - f32(1))
    return out, np.zeros(x.size, np.int64)


# --------------------------------------------------------------- the equations


@jit
def _accumulate(xbasis, xleft, cols, z, w, matrix, vector):
    """The inner products of islfit, both accumulators zeroed first."""
    matrix[:, :] = np.float32(0)
    vector[:] = np.float32(0)
    order, n = xbasis.shape[0], cols.size
    bw = np.empty(n, np.float32)
    for i in range(order):
        for j in range(n):
            bw[j] = w[j] * xbasis[i, cols[j]]
            at = xleft[cols[j]] + i
            vector[at] = vector[at] + bw[j] * z[j]
        for k in range(i, order):
            for j in range(n):
                at = xleft[cols[j]] + i
                matrix[at, k - i] = matrix[at, k - i] + bw[j] * xbasis[k, cols[j]]


@jit
def _solve_y(ybasis, yleft, lines, xcoeff, xterms, matrix, coeff):
    """The inner products of issolve: each x coefficient, along y."""
    matrix[:, :] = np.float32(0)
    coeff[:, :] = np.float32(0)
    order, n = ybasis.shape[0], lines.size
    nx = xcoeff.shape[1]
    for i in range(order):
        for k in range(nx):
            for j in range(n):
                at = yleft[lines[j]] + i
                coeff[k, at] = coeff[k, at] + ybasis[i, lines[j]] * xcoeff[lines[j], k]
        for k in range(i, order):
            for j in range(n):
                at = yleft[lines[j]] + i
                matrix[at, k - i] = (matrix[at, k - i]
                                     + ybasis[i, lines[j]] * ybasis[k, lines[j]])
        if not xterms:
            nx = 1


@jit
def _factor(matrix, epsilon):
    """sfchofac in place, as IRAF calls it: the bands of a row are its columns."""
    nrows, nbands = matrix.shape
    if nrows == 1:
        if matrix[0, 0] > np.float32(0):
            matrix[0, 0] = np.float32(1) / matrix[0, 0]
        return 0
    status = 0
    for n in range(nrows):
        if matrix[n, 0] <= epsilon:
            matrix[n, :] = np.float32(0)
            status = 1
            continue
        matrix[n, 0] = np.float32(1) / matrix[n, 0]
        imax = min(nbands - 1, nrows - n - 1)
        jmax = imax
        for i in range(1, imax + 1):
            ratio = matrix[n, i] * matrix[n, 0]
            for j in range(jmax):
                matrix[n + i, j] = matrix[n + i, j] - matrix[n, j + i] * ratio
            jmax -= 1
            matrix[n, i] = ratio
    return status


@jit
def _back(matrix, coeff):
    """sfchoslv in place."""
    nrows, nbands = matrix.shape
    if nrows == 1:
        coeff[0] = coeff[0] * matrix[0, 0]
        return
    for n in range(nrows):
        for j in range(1, min(nbands - 1, nrows - n - 1) + 1):
            coeff[n + j] = coeff[n + j] - matrix[n, j] * coeff[n]
    for n in range(nrows - 1, -1, -1):
        coeff[n] = coeff[n] * matrix[n, 0]
        for j in range(1, min(nbands - 1, nrows - n - 1) + 1):
            coeff[n] = coeff[n] - matrix[n, j] * coeff[n + j]


# ----------------------------------------------------------------- the surface


class Surface:
    """isinit's descriptor. Columns and lines count from 0 in the calls, from 1 in the
    coordinates."""

    def __init__(self, kind: str, xorder: int, yorder: int, xterms: bool, ncols: int,
                 nlines: int) -> None:
        if xorder < 1 or yorder < 1:
            advice.fail("Illegal order.", "give orders of 1 or more")
        self.kind, self.ncols, self.nlines = kind, ncols, nlines
        spline = _SPLINE.get(kind)
        self.xterms = True if spline else bool(xterms)
        self.xorder, self.yorder = spline or xorder, spline or yorder
        self.nxcoeff = xorder + spline - 1 if spline else xorder
        self.nycoeff = yorder + spline - 1 if spline else yorder
        self.xpieces, self.ypieces = xorder - 1, yorder - 1
        self.xk = self._constants(ncols, xorder, spline)
        self.yk = self._constants(nlines, yorder, spline)
        self.xbasis, self.xleft = basis(kind, np.arange(1, ncols + 1), self.xorder,
                                        self.xpieces, *self.xk)
        self.ybasis, self.yleft = basis(kind, np.arange(1, nlines + 1), self.yorder,
                                        self.ypieces, *self.yk)
        self.xmatrix = np.zeros((self.nxcoeff, self.xorder), f32)
        self.ymatrix = np.zeros((self.nycoeff, self.yorder), f32)
        self.xcoeff = np.zeros((nlines, self.nxcoeff), f32)
        self.coeff = np.zeros((self.nxcoeff, self.nycoeff), f32)

    @staticmethod
    def _constants(n: int, order: int, spline) -> tuple:
        if spline:
            return f32(-0.0), f32(order) / f32(n + 1)
        return -f32(n + 1) / f32(2), f32(2) / f32(n + 1)

    def fit_line(self, cols: np.ndarray, line: int, z: np.ndarray, w: np.ndarray) -> int:
        """islfit."""
        _accumulate(self.xbasis, self.xleft, np.asarray(cols, np.int64),
                    np.asarray(z, f32), np.asarray(w, f32), self.xmatrix,
                    self.xcoeff[line])
        if len(cols) < self.nxcoeff:
            return NO_DEG_FREEDOM
        status = _factor(self.xmatrix, EPSILON)
        _back(self.xmatrix, self.xcoeff[line])
        return status

    def solve(self, lines) -> int:
        """issolve."""
        lines = np.asarray(lines, np.int64)
        _solve_y(self.ybasis, self.yleft, lines, self.xcoeff, self.xterms, self.ymatrix,
                 self.coeff)
        if lines.size < self.nycoeff:
            return NO_DEG_FREEDOM
        status = _factor(self.ymatrix, EPSILON)
        for k in range(self.nxcoeff if self.xterms else 1):
            _back(self.ymatrix, self.coeff[k])
        if not self.xterms:
            self.coeff[1:, 0] = self.coeff[1:, 0] / f32(lines.size)
        return status

    def vector(self, x: np.ndarray, y) -> np.ndarray:
        """isvector along a line: x of each point, and the y they share."""
        x = np.asarray(x, f32)
        if self.kind not in _SPLINE:
            if self.xorder == 1:
                return np.full(x.size, self._curve(self.coeff[0], np.array([y], f32),
                                                   *self.yk)[0], f32)
            if self.yorder == 1:
                return self._curve(self.coeff[:, 0], x, *self.xk)
        xb, xl = basis(self.kind, x, self.xorder, self.xpieces, *self.xk)
        yb, yl = basis(self.kind, np.array([y], f32), self.yorder, self.ypieces, *self.yk)
        return self._sum(xb, xl, yb, yl)

    def at(self, x: np.ndarray, y) -> np.ndarray:
        """iseval at each x."""
        xb, xl = _point_basis(self.kind, x, self.xorder, self.xpieces, *self.xk)
        yb, yl = _point_basis(self.kind, np.array([y], f32), self.yorder, self.ypieces,
                              *self.yk)
        return self._sum(xb, xl, yb, yl)

    def _sum(self, xb, xl, yb, yl) -> np.ndarray:
        total = np.zeros(xb.shape[1], f32)
        yorder = self.yorder
        for i in range(self.xorder):
            part = np.zeros(self.nxcoeff, f32)
            for k in range(yorder):
                part = part + self.coeff[:, yl[0] + k] * yb[k, 0]
            total = total + part[xl + i] * xb[i]
            if not self.xterms:
                yorder = 1
        return total

    def _curve(self, coeff, x, k1, k2) -> np.ndarray:
        """cv_evcheb and cv_evleg: a surface that is a curve, order 1 in the other axis."""
        order = coeff.size
        if order == 1:
            return np.full(x.size, coeff[0], f32)
        c1 = k2 * coeff[1]
        fit = x * c1 + (c1 * k1 + coeff[0])
        before, last = np.ones(x.size, f32), (x + k1) * k2
        sx = last * f32(2) if self.kind == CHEBYSHEV else last
        for i in range(3, order + 1):
            new = sx * last
            if self.kind == CHEBYSHEV:
                new = new - before
            else:
                a, b = _legendre_terms(i)
                new = new * a + before * b
            before, last = last, new
            fit = fit + new * coeff[i - 1]
        return fit.astype(f32)
