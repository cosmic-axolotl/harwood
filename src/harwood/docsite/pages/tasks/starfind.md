Finds the stars in an image without a catalogue, as IRAF's `starfind`. The
image is correlated with a gaussian of `--hwhmpsf` pixels. Every local maximum
of that density above `--threshold` ADU is an object, when no other is within
`--sepmin` HWHM of it. Its centre, magnitude, area, size, ellipticity
(`roundness`), position angle and sharpness come from the moments of the
pixels above the local mean.

```console
$ harwood starfind obj001.fits --hwhmpsf 1.5 --threshold 60
```

Objects are kept within `--roundlo`..`--roundhi`, `--sharplo`..`--sharphi`,
`--maglo`..`--maghi` and with at least `--npixmin` pixels. `--datamin` and
`--datamax` leave bad pixels out of both the density and the moments.
`--wcs` adds the positions in another of the image's systems.

The default output is `image.obj.N`, N being the next free version, and an
output name that starts with "default" counts as the default, as in IRAF.
Unlike [daofind](task:daofind), it needs no estimate of the sky's sigma: the
threshold is in ADU above the local background. The list is IRAF's, line for
line.
