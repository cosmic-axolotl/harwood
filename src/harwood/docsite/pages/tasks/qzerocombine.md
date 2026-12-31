Combines zeros read out by several amplifiers. It is [zerocombine](task:zerocombine), and only
`--process` is different: it runs [quadproc](task:quadproc) over the images first, and not ccdproc.

```console
$ harwood quadproc 'zero*.fits' --output zeros --overscan --trim
$ harwood qzerocombine 'zeros/*.fits' Zero.fits
```

The average of the images of type `zero`, after dropping the highest value of each pixel.

The amplifiers matter to the overscan and the trim. Once these are done, or when all the images are
raw, the combine is the same for any number of them.

## Against IRAF

The same pixels, header and log. IRAF runs quadproc unless told not to, over the zeros themselves.
Here that is asked for, with `--process`.
