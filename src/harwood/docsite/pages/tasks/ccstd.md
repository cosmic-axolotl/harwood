Converts pixel and sky coordinates to standard coordinates (the projected
plane, in arcsec, about the reference point) and back, through a plate
solution, as IRAF's `ccstd`. `--polar` gives the standard coordinates as
radius and angle.

```console
$ harwood ccstd matched.txt --output matched.std --database plate.db --solutions obj001.fits
```

The solution can also be given as parameters, like [cctran](task:cctran). The
output is IRAF's.
