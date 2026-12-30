Makes a mask with 1 in the pixels inside the apertures and 0 outside, following each trace.

```console
$ harwood apmask flat.fits fibres.pl --nfind 12
$ harwood apmask star.fits star.pl --references flat --buffer 3
```

The apertures are found, or taken from `--references`, and traced, as [apall](task:apall) does.
They are not recentred or resized unless you ask, as in IRAF. `--buffer` adds pixels to each
side of every aperture; a negative one takes them off.

Use it to keep the spectra out of a fit of what lies between them, or to count only them. The
file is a `.pl`, which IRAF reads, or FITS, if the name you give ends in `.fits`.

## With IRAF

The same pixels as IRAF 2.18's in the six cases compared, with the dispersion along lines or
columns, with and without a buffer.
