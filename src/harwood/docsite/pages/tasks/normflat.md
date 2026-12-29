Makes a flat field from an exposure of a lamp or of the sky: the image over its
mean, and 1 where it has almost no signal.

```console
$ harwood normflat FlatV.fits nflat.fits --minflat 1000
$ harwood normflat FlatV.fits nflat.fits --sample-section '[100:900,100:900]'
$ harwood flatten m1.fits nflat.fits --output fm1.fits
```

Pixels at `--minflat` or less become 1 and do not count for the mean: dividing by
them would make huge numbers. The level is the mean of `--sample-section`, or the
number in `--norm`. The task says the level and how many pixels it set to 1; if
they are many, `--minflat` is too high.

This keeps the shape of the lamp in the flat, which is right for images. For a
spectrum, take the lamp out with [response](task:response) or
[flat1d](task:flat1d).

The pixels are IRAF 2.18's, bit for bit, in the sessions without `--minflat` and on
a real flat. Two things differ, because IRAF's result is wrong:

- in an image of whole counts, IRAF's low pixels are a little less than 1;
- IRAF counts for the mean the pixels equal to `minflat`, which it then replaces.
