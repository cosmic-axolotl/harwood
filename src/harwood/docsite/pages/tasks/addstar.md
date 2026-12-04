IRAF's `addstar`, ported: the PSF added to an image at chosen positions,
scaled to chosen magnitudes, with Poisson noise from the gain (`--epadu`).
Artificial stars, found and measured again with the same tasks, tell how
complete the photometry is and how biased.

```console
$ harwood addstar m92010.fits m92010.psf.fits m92010.add --minmag 13 --maxmag 17 --nstar 20 --epadu 14
OUTPUT IMAGE: m92010.add.fits
    Added Star: 1 - X: ...
```

The stars are random -- position over the frame, magnitude between
`--minmag` and `--maxmag` -- unless `--photfile` gives a list. The random
numbers are IRAF's own generator, so the same `--seed` gives IRAF's stars.
The list of what was added goes beside the image (`.art`), ready to be
matched against what [daofind](task:daofind) and [allstar](task:allstar)
find. `--nimage` makes several images, numbered.
