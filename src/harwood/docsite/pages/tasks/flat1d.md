Makes a flat field from a lamp whose own light changes along the image, such as the
lamp of a spectrograph. Each line or column is divided by a smooth curve fitted to
it, and what is left is how each pixel answers.

```console
$ harwood flat1d quartz.fits flat.fits --order 25 --grow 4
$ harwood flat1d quartz.fits flat.fits --axis 2 --order 20 --interactive
$ harwood flat1d 'quartz[*,23:40],quartz[*,55:61]' flat.fits,flat.fits --order 15
```

`--axis` is the direction of the fit: 1 along the lines, 2 along the columns. It
should be the dispersion's. `--order` is how closely the curve follows the lamp:
too low, and the lamp's shape stays in the flat; too high, and the curve takes the
pixels with it. Look at one fit with `--interactive` before you settle on it.

Where the fit is below `--minflat` the flat is 1, which changes nothing.

With a section, only that part of the flat is made, and the rest is 1. The third
example puts two slits into the same flat, one after the other.

For a long slit, [response](task:response) fits one curve for all the lines, and
keeps the differences between them.

## With IRAF

The flats are IRAF 2.18's, pixel for pixel, in 14 sessions and on a real lamp.
Two things differ, because IRAF's result is wrong:

- the third example stops in IRAF at the second slit, though it is in its manual;
- IRAF looks at `minflat` only in the lines with a pixel below it. A curve that dips
  under good pixels then gives a flat that is negative or huge. Here it is 1.
