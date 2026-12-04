IRAF's `skymap` script: [skyxymatch](task:skyxymatch) lays a grid over the
reference image and matches it through the two celestial systems, then
[geomap](task:geomap) fits the transformation into `DATABASE`.

```console
$ harwood skymap igal.fits rfk5.fits s.db
...
    X and Y shift: 11.93213  59.79427  (xin  yin)
    X and Y scale: 1.000006  0.9999934  (xin / xref  yin / yref)
    X and Y axis rotation: 101.26181  101.26183  (degrees  degrees)
```

The galactic frame is turned by about 101 degrees against the equatorial
one here; the record holds that rotation for [geotran](task:geotran) or
[sregister](task:sregister).
