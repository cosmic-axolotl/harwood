Takes the lamp's light out of a flat, and leaves how each pixel responds.

```console
$ harwood mkillumflat FlatV.fits --output PixFlatV.fits
$ harwood ccdproc @obj.lis --flatcor --flat PixFlatV.fits
```

The flat is divided by itself, smoothed, and brought back to the level it had. What is
large is gone: the lamp's slope, and also any real change of the detector or of the
telescope's vignetting over the field. What is small stays: pixels, dust, bad columns.

That is right only if the sky lights the detector evenly. If you have images of blank sky,
use [mkskyflat](task:mkskyflat), which puts the sky's illumination in its place.

Only images of type `flat` are taken, unless `--ccdtype` says otherwise. `--inplace` corrects
the flat itself. For spectra use [response](task:response).

Rings of dust wider than the box are taken for illumination and lost. Look at the result, and
make the boxes larger if one is missing.

mkskycor's page, [here](task:mkskycor), has the boxes and the differences from IRAF.
