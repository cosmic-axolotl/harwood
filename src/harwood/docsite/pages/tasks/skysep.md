How far apart two points of the sky are, in arcseconds.

```console
$ harwood skysep 5:30:00 -69:45:00 5:30:36 -69:42:00 --verbose
259.64 arcsec = (5:30:00.00, -69:45:00.0) - (5:30:36.00, -69:42:00.0)
```

Right ascension is in hours, or in degrees with `--raunit deg`; declination is in
degrees. Both may be written `5:30:00` or `5.5`. The two points must be of the
same equinox: [precess](task:precess) changes it.

The separation is IRAF 2.18's. To put a whole list into groups that are close to
each other, use [skygroup](task:skygroup).
