Applies a function to every pixel: the logarithm that makes faint and bright show together,
the square root, the absolute value.

```example
title: The logarithm of a frame
run: harwood imfunction red/obj001.fits log.fits log10
after: reduced
output: |
  red/obj001.fits -> log.fits  function: log10
```

| function | |
|---|---|
| `log10`, `ln` | the logarithm, base 10 and e |
| `alog10`, `aln` | their inverses: 10 and e to the power of the pixel |
| `sqrt`, `square`, `cbrt`, `cube` | roots and powers |
| `abs`, `neg`, `reciprocal` | absolute value, minus the pixel, one over it |
| `cos`, `sin`, `tan`, `acos`, `asin`, `atan` | in radians |
| `hcos`, `hsin`, `htan` | the hyperbolic ones |

The output is real, or double when the input is. `abs` and `neg` keep the input's type; the
negative of an unsigned image is stored as int, because ushort has no room for it.

## Pixels with no value

The logarithm of zero, the square root of a negative, a number too large to write: these
pixels get the value IRAF gives them, are flagged as no data, and a warning counts them.

| function | where | becomes |
|---|---|---|
| `log10`, `ln` | pixel <= 0 | -38, -87.5 |
| `sqrt` | pixel < 0 | 0 |
| `reciprocal` | pixel = 0 | 0 |
| `acos`, `asin` | beyond -1 and 1 | the value at -1 or 1 |
| `alog10`, `aln`, `hcos`, `hsin` | too large | 9.9e36 |

A sky that was subtracted has as many pixels below zero as above, so half
the sky becomes -38 in the logarithm. Add the sky back first, with [imarith](task:imarith).

The variance goes through the function too: times the square of its slope. That is a good
answer while the error is small beside the pixel, and a poor one near zero.

For anything longer than one function, [imexpr](task:imexpr) takes a whole expression.

Pixels as IRAF 2.18's for the twenty functions, on real, double, short, ushort and int images.
One is not: IRAF's reciprocal of a double image is zero everywhere, and harwood's is the
reciprocal.
