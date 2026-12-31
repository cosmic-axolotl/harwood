The best focus of a spectrograph, from exposures of an arc at several focuses.

```console
$ harwood specfocus arc01.fits,arc02.fits,arc03.fits,arc04.fits,arc05.fits --focus 400x-50 --nspectra 3 --ndisp 3
```

`--focus` says the focus of each image: `400x-50` is 400, 350, 300...; a list, `@file` or a keyword
of the header will do too. `--nspectra` and `--ndisp` cut the slit and the dispersion in parts, and
each part has its own best focus: when they are not the same, the detector is tilted, or the field
is curved.

The width is not that of one line. The spectrum is multiplied by itself, moved some pixels: the peak
that makes is as wide as the lines, times the square root of two. All of the lines count, and none has
to be found. So the arc needs narrow lines, and many. `--corwidth` is how far to move it: a little
more than the lines are wide at their base. When it is too short for the widest a warning gives
the value to use.

When the narrowest is the first focus or the last there is a warning too: the best may be past it.

## The graphs

`b` shows the best focus of each part, `p` the profiles, `s` the spectra, `w` the widths against
the focus, and `z` one part alone. `d` leaves out an image, a sample or a point, and the focus is found
again. `?` lists all the keys, and `q` leaves and writes the log. `--no-interactive` only writes
it.

`--cursor` takes the keys from a file, as IRAF's graphics cursor file.

## Against IRAF

The same numbers in the log and the same graphs, with these exceptions. IRAF's divides by zero with less
than 100 pixels along the dispersion. The images of the same focus come in no certain order there,
and here in the one they were given.
