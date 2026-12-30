Shifts every line of an image by the same number of pixels.

```console
$ harwood shiftlines spectrum.fits moved.fits 3
$ harwood shiftlines spectrum.fits moved.fits -2.37 --interp-type spline3
```

A positive shift goes to the right. The size stays the same: what leaves one end
is lost, and `--boundary-type` fills the other. The lines of a cube are shifted
in all its planes.

A whole number moves the pixels as they are: same type, same values, and the
variance and the flags move too. A fraction interpolates, which mixes
neighbours. The noise then looks smaller than it is, and the output has no
variance or flags; harwood says so when the input has them.

To shift in both axes, or by a different amount in each image, use
[imshift](task:imshift).

The world coordinates follow the pixels. A whole shift keeps the input's type; a
fraction writes integers as `real`, and `--pixtype ""` cuts them as IRAF does.

IRAF 2.18 ran every interpolant in both directions, every boundary, whole and
fractional shifts, and M92 and a Skinakas frame: the same pixels bit for bit,
and the same world system.
