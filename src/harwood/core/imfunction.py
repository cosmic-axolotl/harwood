"""IRAF's images.imutil.imfunction and imdivide: a function of every pixel, and a ratio
brought to a level.

From images/imutil/src (imfuncs.gx, imfunction.x, t_imdivide.x) of iraf-community 2.18, in
the type IRAF works in and in its order, so that the pixels are its own.

Translated from IRAF, Copyright (c) 1986 Association of Universities for Research in
Astronomy Inc.; the notice it is distributed under is in LICENSES/IRAF-COPYRIGHT.
"""

from __future__ import annotations

import numpy as np

f32 = np.float32

#: IRAF's MAX_REAL and MAX_EXPONENT, what stands for infinity.
MAX_REAL = float(f32(0.99e37))
MAX_EXPONENT = 38
LOG10E = 0.43429448190325182765

FUNCTIONS = ("log10", "alog10", "ln", "aln", "sqrt", "square", "cbrt", "cube", "abs", "neg",
             "cos", "sin", "tan", "acos", "asin", "atan", "hcos", "hsin", "htan",
             "reciprocal")
#: The functions whose output keeps an integer type.
KEEPS = ("abs", "neg")


def _where(good, function, x, other):
    """`function` of the pixels where it is defined, `other` in the rest."""
    out = np.full(x.shape, other, np.float64)
    out[good] = function(x[good])
    return out


def apply(name: str, data: np.ndarray, double: bool = False):
    """The function of each pixel, in real or in double, and where the pixel has none:
    there the value is the one IRAF gives it."""
    kind = np.float64 if double else f32
    a = np.asarray(data, kind)
    x = a.astype(np.float64)
    good = np.ones(a.shape, bool)
    if name in ("log10", "ln"):
        good = x > 0
        if name == "log10":
            out = _where(good, lambda v: LOG10E * np.log(v), x, -MAX_EXPONENT)
        else:
            out = _where(good, np.log, x, -MAX_EXPONENT * np.log(10.0))
    elif name in ("alog10", "aln"):
        base = 10.0 if name == "alog10" else float(kind(np.e))
        top = MAX_EXPONENT if name == "alog10" else float(kind(np.log(
            float(kind(10.0 ** MAX_EXPONENT)))))
        good = x < top                          # too small to be told from 0 is 0
        out = _where(good & (x > -top), lambda v: np.power(base, v), x, 0.0)
        out[~good] = MAX_REAL
    elif name == "sqrt":
        good = x >= 0
        out = _where(good, np.sqrt, x, 0.0)
    elif name in ("square", "cube"):
        with np.errstate(over="ignore"):
            out = a * a if name == "square" else a * a * a
        good = np.isfinite(out) | ~np.isfinite(a)
        out = np.where(good, out, np.copysign(kind(MAX_REAL), out))
    elif name == "cbrt":
        out = np.copysign(np.power(np.abs(x), float(kind(1) / kind(3))), x)
        out = np.where(x == 0, 0.0, out)
    elif name == "abs":
        out = np.abs(a)
    elif name == "neg":
        out = -a
    elif name in ("cos", "sin", "tan", "atan", "htan"):
        out = {"cos": np.cos, "sin": np.sin, "tan": np.tan, "atan": np.arctan,
               "htan": np.tanh}[name](x)
    elif name in ("acos", "asin"):
        good = np.abs(x) <= 1
        out = (np.arccos if name == "acos" else np.arcsin)(np.clip(x, -1.0, 1.0))
    elif name in ("hcos", "hsin"):
        top = float(kind(np.log(float(kind(10.0 ** MAX_EXPONENT)))))
        good = np.abs(x) < top
        out = _where(good, np.cosh if name == "hcos" else np.sinh, x, MAX_REAL)
        if name == "hsin":
            out = np.where(good, out, np.copysign(MAX_REAL, x))
    elif name == "reciprocal":
        # IRAF hands its double version a constant in real, and gets zeros from it
        good = x != 0
        out = _where(good, lambda v: 1.0 / v, x, 0.0)
    else:
        raise ValueError(f"unknown function {name}")
    with np.errstate(over="ignore"):
        return np.asarray(out, kind), good


def variance(name: str, data, out, var, good) -> np.ndarray:
    """The variance of the function, to first order; 0 where it is not defined."""
    x, y = np.asarray(data, float), np.asarray(out, float)
    with np.errstate(all="ignore"):
        slope = {
            "log10": lambda: LOG10E / x, "ln": lambda: 1 / x,
            "alog10": lambda: np.log(10.0) * y, "aln": lambda: y,
            "sqrt": lambda: 0.5 / y, "square": lambda: 2 * x,
            "cbrt": lambda: 1 / (3 * y * y), "cube": lambda: 3 * x * x,
            "abs": lambda: np.ones(x.shape), "neg": lambda: np.ones(x.shape),
            "cos": lambda: np.sin(x), "sin": lambda: np.cos(x), "tan": lambda: 1 + y * y,
            "acos": lambda: 1 / np.sqrt(1 - x * x), "asin": lambda: 1 / np.sqrt(1 - x * x),
            "atan": lambda: 1 / (1 + x * x), "hcos": lambda: np.sinh(x),
            "hsin": lambda: np.cosh(x), "htan": lambda: 1 - y * y,
            "reciprocal": lambda: y * y,
        }[name]()
        new = slope * slope * np.asarray(var, float)
    return np.where(good & np.isfinite(new), new, 0.0)


def mean(data: np.ndarray) -> np.float32:
    """The mean as imdivide has it: a line at a time, in real."""
    lines = np.asarray(data, f32).reshape(-1, data.shape[-1])
    sums = np.add.accumulate(lines, axis=1, dtype=f32)[:, -1]
    return f32(np.add.accumulate(sums, dtype=f32)[-1] / f32(data.size))


def divide(a, b, constant: float) -> np.ndarray:
    """advzr: the ratio in real, `constant` where the denominator is zero."""
    a, b = np.asarray(a, f32), np.asarray(b, f32)
    zero = b == 0
    return np.where(zero, f32(constant), a / np.where(zero, f32(1), b)).astype(f32)
