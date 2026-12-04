IRAF's `sregister` script: [skymap](task:skymap) fits the transformation
between the celestial systems into a temporary database,
[geotran](task:geotran) resamples each input onto the reference's grid, and
with `--wcsinherit` [wcscopy](task:wcscopy) gives the outputs the reference's
WCS.

```console
$ harwood sregister ifk4.fits rfk5.fits ifk4_s.fits
...
Transforming image ifk4.fits to image ifk4_s.fits
    Using transform ifk4.fits in database sregister.db
```

The pixels are IRAF's. Use it when the frames' WCSs are in different systems
(a B1950 FK4 plate against a J2000 survey, say); when they share one,
[wregister](task:wregister) does the same with less work.
