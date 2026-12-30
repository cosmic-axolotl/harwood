Replaces each pixel by the median of a ring around it. The pixel and its neighbours do not take
part, so what is smaller than the hole disappears.

```example
title: The stars taken out of a frame
run: harwood rmedian red/obj001.fits sky.fits 5 8
after: reduced
output: |
  Ring rin=5.0 rout=8.0 median filter red/obj001.fits to sky.fits
  -> sky.fits
```

The brightest pixel falls from 17631 counts to 610, on a sky of 290. The image less this one,
with [imarith](task:imarith), has the stars on a sky of 0, whatever the shape of the
background:

```console
$ harwood imarith obj001.fits - sky.fits stars.fits
```

Make the hole wider than what is to go, some 2 FWHM of the stars, and the ring thin: it has to
fit where the background does not change. What is larger than the ring, a galaxy, stays in the
"sky", and is lost in the difference.

`--ratio` and `--theta` make the ring an ellipse, for elongated stars; `--rinner 0` fills it, and
it is a [median](task:median) in a circle. A median of an even number of values is the lower of
the two in the middle. `--zloreject`, `--zhireject` and `--boundary` are
[median](task:median)'s.

[frmedian](task:frmedian) is the same over a histogram, and [rmode](task:rmode) takes the mode.
A ring with no pixels in it, as 1.1 to 1.3, is refused; IRAF writes -3.4e38 everywhere. The
pixels are IRAF 2.18's, a real frame of M92 included.
