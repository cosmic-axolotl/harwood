Smooths images with a Gaussian: each pixel becomes the mean of those around it, the near ones
weighing more.

```example
title: Smooth a frame with a sigma of 1.5 pixels
run: harwood gauss red/obj001.fits smooth.fits 1.5
after: reduced
output: |
  -> smooth.fits
```

The brightest pixel falls from 17631 counts to 7768, and the light it lost is in its
neighbours: the total stays. A star of width s comes out with sqrt(s² + sigma²), so to bring an
image to the seeing of a worse one, use sigma = sqrt(worse² - better²), with the widths as
sigmas and not FWHM (FWHM = 2.355 sigma). [psfmatch](task:psfmatch) does it from the stars
themselves.

| | |
|---|---|
| `--ratio` | the minor sigma over the major one; 0 smooths in one direction only |
| `--theta` | degrees from the x axis to the major one |
| `--nsigma` | how far the kernel goes, 4 sigmas |
| `--no-bilinear` | one kernel in two dimensions, cut in a circle |

When the axes of the Gaussian are the image's, lines are smoothed first and columns after, which
is the same thing and much faster. The two differ in the last digits: the first has the corners
beyond `--nsigma`, the other does not.

```console
$ harwood gauss spec2d.fits smooth.fits 2 --ratio 0
$ harwood gauss 'obj*.fits' '%obj%smo%' 2 --ratio 0.5 --theta 30
```

The first smooths a spectrum along its lines and leaves the columns alone.

The output has the input's pixel type: an image of integers loses the fractions, and the run
says so. Make it real first with [chpixtype](task:chpixtype). Smoothed noise is no longer
independent from pixel to pixel, so an error measured from its scatter comes out too small.

Past the edge the kernel finds `--boundary`, as in [median](task:median). The pixels are IRAF
2.18's, a real frame of M92 included.
