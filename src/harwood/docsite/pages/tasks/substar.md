IRAF's `substar`, ported: the PSF, scaled to each star's magnitude and placed
at its position, subtracted from the image out to `--psfrad`. What is left
shows how good the PSF and the fits were.

```console
$ harwood substar m92010.fits m92010.als m92010.psf.fits m92010.s --psfrad 9
SUBTRACTING - Star:    2 X =  202.90 Y =    3.11 Mag =   19.41
...
A total of 273 stars were subtracted out of a possible 273
```

`--exfile` names stars to leave in: give it the `.pst` and the PSF stars
stay while their neighbours go, which is how a cleaner PSF is made --
[psf](task:psf) again on that image. Pixels above `--datamax` are left
alone.
