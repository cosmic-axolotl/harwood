Corrects the frames of an infrared array for non-linearity. As a pixel fills up,
each new electron counts a little less than the one before; the correction is

    counts x (coeff1 + coeff2 x + coeff3 x²),   x = counts / 32767

```console
$ harwood irlincor n1.fits n1l.fits --coeff1 1.0 --coeff2 0.1 --coeff3 0.01
$ harwood irlincor @night.lis @corrected.lis --coeff2 0.1 --section "[1:128,*]"
```

The coefficients belong to one detector and are measured from exposures of a
steady lamp with different times. Run it before anything is taken off the
frames: it works on the counts as they were read. `--section` corrects a part of
the image and copies the rest.

The default coefficients change nothing. `--maxadu` is for coefficients that
were normalised to something other than 32767, IRAF's only choice; counts above
it are warned about. The output keeps the input's pixel type, and the variance,
if there is one, goes through the slope of the curve.

IRAF 2.18 gives the same pixels, bit for bit, on short, unsigned, integer, real
and double images, a cube, a spectrum and with sections.
