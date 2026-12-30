Enlarges or reduces an image, or a part of it, by interpolation.

```console
$ harwood magnify m92.fits big.fits 2
$ harwood magnify m92.fits part.fits 4 --x1 100 --x2 150 --y1 200 --y2 250
$ harwood magnify m92.fits small.fits -2.5 --interpolation drizzle
```

The magnification is output pixels per input pixel: 2 doubles the size and 0.5
halves it. A negative number is the opposite, -2.5 being one pixel for each 2.5.
With `--ymag` left out it is the same as `--xmag`; IRAF asks for both. `--dx` and
`--dy` give the step in input pixels instead.

`--x1`, `--x2`, `--y1` and `--y2` choose the part, in input pixels. They may have
fractions, and may go past the edges, where `--boundary` decides the values.

## Reducing

The interpolant looks only at the pixels near each new one. When the step is
larger than that, `linear` or `spline3` skip pixels, and with them light and
signal. `drizzle` averages everything a new pixel covers. For whole steps,
[blkavg](task:blkavg) is simpler and keeps the uncertainty.

## Flux

`--fluxconserve`, the default, multiplies by the area of the new pixel: a star
keeps its counts, and the sky level changes. `--no-fluxconserve` keeps the level.

Interpolation mixes neighbouring pixels, so the noise of the result looks
smaller than it is, and the output carries no variance and no flags. harwood
says so when the input has them.

Integers are written as `real`; `--pixtype ""` cuts them to the input's type, as
IRAF does. IRAF 2.18 ran every interpolant enlarging and reducing, every
boundary, lines and images, and M92 and a Skinakas frame: the same pixels bit
for bit, and the same world system.
