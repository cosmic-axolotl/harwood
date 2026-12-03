StarFinder's synthetic stellar field: each star of the list is the PSF moved to its place by
a fraction of a pixel and scaled to its flux.

```console
$ harwood image_model field.sf.ecsv field.psf.fits field.model.fits --like field.fits
$ harwood image_model stars.ecsv psf.fits fake.fits --ncols 512 --nlines 512 --background sky.fits
```

The list is 1-based x, y and flux, as [starfinder](task:starfinder) writes it. The size (and
the header) come from `--like`, or `--ncols` and `--nlines`.
