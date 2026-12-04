IRAF's `wcsmap` script: [wcsxymatch](task:wcsxymatch) lays a grid over the
reference image and matches it through the two WCSs, then
[geomap](task:geomap) fits the transformation into `DATABASE`, a record per
input named after it. [geotran](task:geotran) or
[wregister](task:wregister) can then resample.

```console
$ harwood wcsmap iicrs.fits rfk5.fits w.db

Coordinate list: imxymatch.1  Transform: iicrs.fits
    Results file: 
Coordinate mapping status
    X fit ok.  Y fit ok.
    Xin and Yin fit rms: 4.656809E-4  4.051303E-4
...
    X and Y axis rotation: 1.99967  1.99961  (degrees  degrees)
```

The grid (`--nx`, `--ny`, `--xmin`..`--ymax`), the fit (`--fitgeometry`,
`--function`, orders, rejection) and the record are IRAF's.
