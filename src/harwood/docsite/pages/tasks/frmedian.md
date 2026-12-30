[rmedian](task:rmedian) over pixels made integers first, as [fmedian](task:fmedian) does with a
window.

```example
title: The stars taken out
run: harwood frmedian red/obj001.fits sky.fits 5 8 --zmin 0 --zmax 2000
after: reduced
output: |
  Pixels from 0. to 2000. mapped to integers from -32768 to 32767
  -> sky.fits
```

The output goes in steps of (zmax - zmin) / (hmax - hmin), 0.03 counts there. Without `--zmin`
and `--zmax` they are the image's minimum and maximum.

In IRAF it is the faster of the two. In harwood both take the same time, and
[rmedian](task:rmedian) loses nothing: prefer it, and keep this one for a script brought from
IRAF. The pixels are IRAF 2.18's.
