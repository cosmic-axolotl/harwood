The centre of a star near a given place. It is quick, and enough to see how much the telescope
moved between exposures: give the same place for all, and compare.

```example
title: The same star in three exposures
run: harwood imcntr red/obj001.fits,red/obj002.fits,red/obj003.fits 75 38 --cboxsize 9
after: reduced
output: |
  [red/obj001.fits] x:   74.701   y:   38.228
  [red/obj002.fits] x:   76.977   y:   36.914
```

The columns of the box are added up, and the lines, and the centre is where what is over the mean
balances. The box, `--cboxsize`, should have the star and little else: some 2 FWHM. If the centre
is more than a pixel from the place given, the box moves there and it is done once more, and only
once. A star that moved by more than half a box is not found.

For the centres of many stars, with their errors, there is [center](task:center). To bring the
exposures to one place, [xregister](task:xregister).

## Against IRAF

The same to the last decimal, but for a star at the edge of the image. There the box is cut and
is no longer square, and IRAF takes the wrong pixels for y.
