"""evexpr's functions: in double, and rounded to a real once, as f2c compiles IRAF's.
numpy's functions of a float32 are a last bit away on some processors."""

import math

import numpy as np
import pytest

from harwood.core import evexpr

f32 = np.float32
R = float(f32(57.2957795))
LOG10E = 0.43429448190325182765


def _angle(x):
    return float(f32(f32(x) / f32(57.2957795)))


WANTED = {
    "log10": lambda x: LOG10E * math.log(x),
    "log": math.log, "exp": math.exp, "sqrt": math.sqrt,
    "sin": lambda x: math.sin(_angle(x)), "cos": lambda x: math.cos(_angle(x)),
    "tan": lambda x: math.tan(_angle(x)), "atan": lambda x: math.atan(x) * R,
}


@pytest.mark.parametrize("name", WANTED)
def test_a_function_is_rounded_once(name):
    for x in f32(np.random.default_rng(1).uniform(0.01, 80, 2000)):
        ours = evexpr.call(name, [evexpr.Operand("real", x)])
        assert ours.type == "real" and ours.value == f32(WANTED[name](float(x))), x


def test_a_power_is_rounded_once():
    rng = np.random.default_rng(2)
    for x, y in zip(f32(rng.uniform(0.01, 80, 2000)), f32(rng.uniform(-3, 3, 2000)),
                    strict=True):
        ours = evexpr._apply("**", evexpr.Operand("real", x), evexpr.Operand("real", y))
        assert ours.value == f32(math.pow(float(x), float(y))), (x, y)


def test_a_whole_power_is_f2c_s_product():
    def power(x, n):
        return evexpr._apply("**", evexpr.Operand("real", f32(x)),
                             evexpr.Operand("int", n)).value

    assert power(3.7, 3) == f32(float(f32(3.7)) ** 3)
    assert power(2, -2) == f32(0.25) and power(5, 0) == 1
    assert np.isinf(power(0, -1))
