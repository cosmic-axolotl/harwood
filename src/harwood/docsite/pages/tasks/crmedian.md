The simplest of the detectors: a pixel too far from the median of the 5 x 5 pixels around it is
a cosmic ray, and takes the median's value. It is quick and catches everything that is sharp.
That includes the cores of stars.

```example
title: A frame of a star field, and what is wrong with it
run: harwood crmedian red/obj001.fits clean.fits --crmask hits.fits --var0 6.25 --var1 0.5
after: reduced
output: |
  too many to be only that
```

It took 878 pixels of that frame, and nearly all of them are stars. For images with stars use
[craverage](task:craverage) or [cosmicrays](task:cosmicrays); crmedian is for what has nothing
sharp of its own: darks, flats, a sky, a smooth galaxy, a spectrum with wide lines.

## The noise

Far is counted in sigmas, and there are two ways to have them:

- `--var0`, `--var1` and `--var2` are a model, in counts: `sqrt(var0 + var1*median +
  var2*median^2)`. For a CCD, `var0` is (read noise / gain) squared and `var1` is 1 / gain. The
  frame above has 5 electrons and 2 electrons a count: 6.25 and 0.5.
- with the three at 0, the sigma is measured in the image, in squares of `--ncsig` x `--nlsig`
  pixels. In a square with many stars it comes out large.

A pixel is hit from `--hsigma` over the median, or `--lsigma` under it.

## Looking at the limits

`--median`, `--sigma` and `--residual` write the images it worked with. The residual is
(pixel - median) / sigma, so the limits are values of it: look at it with
[display](task:display) from -5 to 5, and see what each limit would take.

```console
$ harwood crmedian dark.fits "" --crmask hits.fits --residual res.fits
```

An output of `""` is none: here only the mask and the residual are written.

The output has the pixels hit in its DQ, as cosmic rays or, those under the median, as bad
pixels. To cross them by interpolation instead of the median, give the mask to
[crfix](task:crfix), after [crgrow](task:crgrow) if their edges are left.

## Against IRAF

Pixels, medians, sigmas and masks are IRAF 2.18's, a real frame of M92 included. Three things
differ:

- of an image of integers IRAF writes the median, the sigma and the residual as integers, a
  sigma of 8.5 as 8; here they are real;
- a mask with a name in `.pl` comes out of IRAF with its first line only, and the rest empty;
  here it is whole. Its FITS masks are right;
- an image smaller than the square of the sigma takes it, in IRAF, from memory nobody wrote.
  Here it is measured in the whole image.
