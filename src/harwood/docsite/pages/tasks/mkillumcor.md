Makes an illumination correction from a flat, to take the lamp's light out of it.

```console
$ harwood mkillumcor FlatV.fits --output IllumV.fits
$ harwood ccdproc @obj.lis --flatcor --flat FlatV.fits --illumcor --illum IllumV.fits
```

A flat has two things in it: how each pixel responds, and how the lamp lit the detector.
Dividing by it puts the second into the images. This task smooths the flat and gives one over
that; with `--illumcor`, [ccdproc](task:ccdproc) then undoes it, and only the pixels' part is
left.

That is right only if the sky lights the detector evenly. If you have images of blank sky,
use [mkskycor](task:mkskycor) or [mkskyflat](task:mkskyflat).

To do the same to the flat itself, once, use [mkillumflat](task:mkillumflat).

Only images of type `flat` are taken, unless `--ccdtype` says otherwise. The values are
small, one over the counts of the flat. Where the smooth flat is zero, `--divbyzero` is
written, and a notice says how many pixels had it.

mkskycor's page has the boxes and the differences from IRAF.
