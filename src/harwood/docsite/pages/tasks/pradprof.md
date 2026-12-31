The radial profile of a star: each pixel at its own distance from the centre.

```example
title: The centre of a star, and the pixels around it
run: harwood pradprof red/obj001.fits 75 38 --radius 1.5 --list
after: reduced
output: |
  # [red/obj001.fits]   xcntr:  74.58   ycntr:  38.40
  # az1:   0.00   az2: 360.00
  0.70   15865.17
  0.58   17497.23
```

`--list` lists the radius and the value of each pixel. Without it they are a graph:

```console
$ harwood pradprof obj001.fits 512 498
$ harwood pradprof obj001.fits 512 498 --az1 0 --az2 90 --marker circle
$ harwood pradprof obj002.fits 512 498 --append --marker box
```

A round star alone in the sky is one narrow curve. If it is a wide band, the star is not round, or
the centre is not good; points above it, far from the centre, are a neighbour; a flat top is
a saturated star.

- The centre is found from the sums along the lines and columns of a box of `--cboxsize` pixels. The
  star must be in it: with a poor first guess, make it larger. `--no-center` takes the place
  as it is.
- `--az1` and `--az2` take only some directions, in degrees from x towards y. To see whether a star is
  elongated, draw one direction and `--append` the one at 90 degrees.
- Several images may be given, with the star at the same place in all.

[imexamine](task:imexamine) does this with a key and fits a profile, and [ringavg](task:ringavg) gives
the mean in rings.

## Against IRAF

The centre, the radii and the values are IRAF's, but two things about the azimuth:

- IRAF's goes from the pixel to the centre, and so is 180 degrees from what its help says. Here it
  goes from the centre to the pixel. To repeat something done in IRAF, add 180 to `--az1` and `--az2`.
- When the limits go through 0, as -30 to 30, IRAF takes only one side of it. Here both are taken.
