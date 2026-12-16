Makes or edits an image's celestial WCS, as IRAF's `mkcwcs`: the reference
pixel and its RA and Dec, the scale in arcsec per pixel, the position angle
and the handedness, in a projection such as TAN. The RA is in hours.

```console
$ harwood mkcwcs obj001.fits --ra 10.008333 --dec 2.3333 --scale 0.5 --pa 3 --rapix 250.5 --decpix 200.5
```

`--wcsref` starts from another image's WCS, which the other parameters then
change. Values left unset keep the ones in the image. For a WCS fitted to
stars rather than one given by hand, see [ccmap](task:ccmap) and
[ccsetwcs](task:ccsetwcs).
