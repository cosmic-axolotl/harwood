IRAF's `wregister` script: [wcsmap](task:wcsmap) fits the transformation
between the WCSs into a temporary database, [geotran](task:geotran)
resamples each input onto the reference's grid, and with `--wcsinherit`
(the default) [wcscopy](task:wcscopy) gives the outputs the reference's WCS.

```console
$ harwood wregister iicrs.fits rfk5.fits iicrs_w.fits
...
Transforming image iicrs.fits to image iicrs_w.fits
    Using transform iicrs.fits in database wregister.db
```

The pixels are IRAF's. The grid and fit parameters are wcsmap's; the
interpolation and output ones are geotran's.
