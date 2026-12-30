[mode](task:mode) for large windows: the pixels are made integers first, and the window's
median is followed on their histogram. On a 2048 x 2048 image, with a 15 x 15 window, it takes
about a sixth of the time.

```example
title: The sky, quickly
run: harwood fmode red/obj001.fits sky.fits 15 15 --zmin 0 --zmax 2000 --zhireject 400
after: reduced
output: |
  Pixels from 0. to 2000. mapped to integers from -32768 to 32767
  -> sky.fits
```

`--zmin` and `--zmax` are the values that become `--hmin` and `--hmax`, as in
[fmedian](task:fmedian). What is outside them counts as the limit. With the image's own minimum
and maximum, which are used when they are not given, one saturated star makes the steps wide: of
0 to 65535 counts, a step is 1 count, and of 0 to 2000, 0.03.

The mode is 3 x median - 2 x mean of the integers; mapped back it stays within `--zmin` and
`--zmax`. Beside bright stars it is too low, as in [mode](task:mode), and `--zhireject` leaves
them out.

The pixels are IRAF 2.18's.
