The noise you should expect in the sky, from its level and the detector's numbers.
It is the `sigma` that [daofind](task:daofind) and [phot](task:phot) ask for.

```console
$ harwood findthresh 100 --gain 2.3 --readnoise 13
   sigma (computed) = 8.685 (ADU)
$ harwood findthresh --images n1.fits --section '[100:200,300:400]' --gain GAIN --readnoise RDNOISE
```

The level is in counts, **with the sky still in**: after the sky is taken off
there is no level to compute a noise from. `--gain` and `--readnoise` are numbers
or keywords of the image.

With `--images` it also measures. If the measured sigma is much larger than the
computed one, the section has more than sky in it: a star, a gradient, fringes.
Choose another, or look at it with [imexamine](task:imexamine).

For an image that is several frames together, say how many and how:
`--nframes 5 --coaddtype average`, or `sum`.

The numbers and the lines are IRAF 2.18's, rounded to three decimals.
