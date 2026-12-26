Divides images by a flat field, and nothing else.

```console
$ harwood flatten n1.fits,n2.fits flat.fits --output "f_"
$ harwood flatten n1.fits flat.fits --output n1.fits --minflat 0.05
```

Without `--output` the results go to this run's own directory. IRAF writes over
the images; naming them as the output does the same.

`--minflat` is for dead pixels: where the flat is that or less, the image is
divided by 1. Where the flat is 0 the output is 0, and the DQ says there is no
data. The flat is used as it is: give one with a level near 1, which
[bscale](task:bscale) `--bscale mode` makes. `--logfile` appends the log IRAF
keeps.

[ccdproc](task:ccdproc) does this as one of its steps, scales by the flat's mean
and marks the header so that nothing is corrected twice; flatten will do it
again if asked.

The pixels are IRAF 2.18's, bit for bit, in the five sessions compared.
