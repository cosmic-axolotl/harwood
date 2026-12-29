Divides images by their mean, so that their level is 1.

```console
$ harwood normalize flat.fits --output nflat.fits
$ harwood normalize 'flat*.fits' --output n_ --sample-section '[100:900,100:900]'
$ harwood normalize flat.fits --output flat.fits --lower 1000 --upper 50000
```

The level is the mean of `--sample-section`, among the pixels between `--lower` and
`--upper`, or the number in `--norm`. Pixels the DQ says are bad or saturated do not
count. Without `--output` the results go to this run's own directory. IRAF writes
over the images; naming them as the output does the same.

The header gets `CCDMEAN = 1`, so [ccdproc](task:ccdproc) uses the flat as it is.
For a flat with dead pixels use [normflat](task:normflat), which makes them 1.

The pixels are IRAF 2.18's, bit for bit, in six sessions and on a real flat. IRAF's
own task stops with its default section, `[]`, which its imstatistics no longer
reads; there, write `sample_section="[*,*]"`.
