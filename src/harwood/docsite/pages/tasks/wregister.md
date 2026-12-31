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

If no part of the input falls in the reference, a warning says so. The output is then only the
edge of the input repeated, which looks like an image; IRAF writes it without a word.
