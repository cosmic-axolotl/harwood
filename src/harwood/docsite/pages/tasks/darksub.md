Takes a dark off images, scaled to the exposure time of each.

```console
$ harwood darksub obs1,obs2 d1,d2 dark.fits
  d1 = obs1 - 0.5 * dark.fits
  d2 = obs2 - 2 * dark.fits
$ harwood darksub @obs.lis @obs.lis dark.fits
```

**Take the bias off first**, from the dark and from the images. The dark current
grows with time and the bias does not: a dark with its bias in, scaled by two,
takes off two biases. When [ccdproc](task:ccdproc) took it off one of them and not
the other, harwood says so. ccdproc also does this whole step, with `--darkcor`,
and marks the header so that it is not done twice; darksub will do it again if
asked.

The exposure time is DARKTIME, or EXPTIME where there is none; `--exposure` names
another keyword. An image without a time, or with a time of 0, is left out and
named.

## With IRAF

In real the images are IRAF 2.18's, to the last bits. Two things differ:

- The output is in real. IRAF's default is the input's type, `--pixtype ""` here.
- With an output in whole counts, IRAF drops the fractions of the dark before it
  subtracts, and takes off half a count too little on average. Here the result is
  rounded to the nearest count, and a count below 0 stays at 0 in an unsigned
  image instead of turning into 65535.
