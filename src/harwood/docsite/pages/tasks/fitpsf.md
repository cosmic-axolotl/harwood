Fits a gaussian to each star of a list, or takes its moments: where it is, how
wide, how flat and to which side, how bright, and the sky under it. Run over a
frame, the table shows the focus, the tracking and the seeing.

```console
$ harwood fitpsf obj001.fits --box 11 --coords obj001.coo --function elgauss
```

| `--function` | what comes out |
|---|---|
| `radgauss` | a round gaussian: `x`, `y`, `rsigma`, `amplitude`, `sky` |
| `elgauss` | an elliptical one: `xsigma` and `ysigma`, along its axes, and `rot`, the angle in degrees |
| `moments` | no model: `rgyrat`, the radius of gyration, `ellip`, the ellipticity, and `rot`, of the light over the lowest pixel of the box |

`fwhm`, in pixels, is 2.355 times the sigma (for `elgauss`, of the geometric mean
of the two). IRAF gives the sigma alone.

`--box` is the width of the square fitted, three or four FWHM. Real stars have
wings a gaussian has not, so the sigma leans on the box: compare only fits made
with the same one. `--nreject 2 --kreject 3` fits again without the pixels far
from the model. The noise of each pixel, from `--epadu` and `--readnoise`, is
its weight; `--noise constant` weighs them all alike.

To carry a PSF to other stars there is [psf](task:psf). For one star at a
time, with its profile drawn, [radprof](task:radprof).

## The errors are not IRAF's

The values are IRAF's, digit for digit as it prints them. The errors in
harwood's table are the formal errors of the fit, and the test suite holds them
to the scatter of two hundred simulated stars. IRAF's are something else: it
takes the square root of what already is an error, and divides it by the square
root of the number of pixels. `--format iraf` writes IRAF's `.psf` file, with
IRAF's errors, for what reads it.

Two smaller things in `elgauss`. When IRAF exchanges the two sigmas, to have the
larger first, it leaves their errors where they were; harwood exchanges those
too. And with `--no-emission` IRAF starts the fit from a peak of the wrong sign;
harwood starts from the right one and stops as near the same minimum, a few
units away in the fifth figure, though on a star almost round the angle can be a
degree or two away.

## With the cursor

`--interactive` or `--icommands`, with [phot](task:phot)'s keys: space fits at
the cursor and writes, `f` fits without writing, `n` and `m` go through the
list, `l` fits the rest, and `:function elgauss`, `:box 9` and the others change
what follows.
