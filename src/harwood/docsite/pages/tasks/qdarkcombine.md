Combines darks read out by several amplifiers. It is [darkcombine](task:darkcombine), with
IRAF's settings for these:

```console
$ harwood quadproc 'dark*.fits' --output darks --overscan --trim --zerocor --zero Zero.fits
$ harwood qdarkcombine 'darks/*.fits' Dark.fits
```

The average of the images of type `dark`, scaled by the exposure, with what is far from the others
rejected by `avsigclip`. darkcombine drops the highest value of each pixel instead. avsigclip needs
at least three images.

`--process` runs [quadproc](task:quadproc) over the images first, in place.

## Against IRAF

The same pixels, header and log. IRAF processes the darks themselves unless told not to; here that is
asked for, with `--process`.
