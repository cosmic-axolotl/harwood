Makes a sky flat: a flat with the illumination of images of blank sky.

```console
$ harwood mkskyflat blankV.fits --output SkyFlatV.fits --flatcor --flat FlatV.fits
$ harwood ccdproc @obj.lis --flatcor --flat SkyFlatV.fits
```

The lamp's flat is good for the pixels, as it has many counts, and wrong for the slow
changes over the field. The blank sky is the opposite. This task divides the sky by the flat,
smooths it as [mkskycor](task:mkskycor) does, and multiplies the flat by the result. Dividing
by that one image is the same as `--flatcor` and `--illumcor` together.

`--flat` is always needed. The input may also be an image mkskycor made: it is not
smoothed again.

mkskycor's page has the boxes, what to look at, and which of the five tasks to use.

## With IRAF

The pixels of IRAF 2.18, bit for bit, when the flat has its mean in the header (`CCDMEAN`).
When it does not, IRAF leaves the flat's level in the result, some thousands of times
larger; here the flat's mean is taken out in both cases. After ccdproc there is no
difference. The two errors of IRAF told in [mkskycor](task:mkskycor) are not here.
