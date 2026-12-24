Fits a surface to an image and writes the surface, the image less it, the image
over it, or the image with what stood out replaced by it: a background with a
gradient, the illumination of a flat.

```console
$ harwood imsurfit sky.fits flat.fits 2 2 --type-output residual --xmedian 20 --ymedian 20
$ harwood imsurfit dome.fits norm.fits 4 4 --type-output response --function spline3
$ harwood imsurfit frame.fits clean.fits 3 3 --type-output clean --niter 5 --upper 4 --ngrow 1
```

The two numbers are the orders in x and in y: 1 is a constant, 2 a slope; for the
splines, how many pieces. `--function` is legendre, chebyshev, spline3 or spline1.
Without `--cross-terms` the polynomials have no term in both x and y.

**What is fitted.** Everything, or the `--regions`: `rows` and `columns` as ranges
("1-50,80-120"), a `border` of so many pixels, a `circle` or what is outside it
(`invcircle`, "xcenter ycenter radius" -- a galaxy left out of its sky), or
`sections` from a file with "x1 x2 y1 y2" a line.

**What is left out.** With `--niter`, pixels beyond `--lower` and `--upper` sigmas
of the surface, and those within `--ngrow` of them, and the surface is fitted
again. Or fit medians: `--xmedian` and `--ymedian` make each point the median of a
box, which ignores stars smaller than half of it. The two do not go together, and
clean needs the first.

The output has the input's pixel type, as in IRAF. For a ratio of an integer image
that leaves only 0, 1 and 2: harwood warns, and `--pixtype real` keeps the decimals.

Of 40 sessions run in IRAF 2.18, 38 give the same pixels, bit for bit, and one is
refused by both, with too few columns for its order. The last is a defect of IRAF's: a Legendre surface of order 1 in y and 4 or so in x is
fitted right and then evaluated as if it were a Chebyshev one, which bends it; here
it is evaluated as what it is. One thing IRAF does is kept: among rejected pixels
that touch, one that `--ngrow` has already covered does not grow in its turn.
