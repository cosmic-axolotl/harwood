Changes the celestial system of an image's WCS -- from FK4 B1950 to ICRS, to
galactic, and so on -- in place, as IRAF's `imcctran`. The pole and the CD
matrix are refitted on a grid of `--nx` by `--ny` points, and the result is
reported.

```console
$ harwood imcctran old.fits j2000 --update
```

Without `--update` it only reports what the new WCS would be. The values and
the header are IRAF's.
