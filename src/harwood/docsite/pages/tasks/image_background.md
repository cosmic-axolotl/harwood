StarFinder's background of a stellar field: the median of each box of `--step` pixels (or
the image median-filtered with that box, `--sky-median`), interpolated over the image,
bicubic or bilinear.

```console
$ harwood image_background field.fits field.bg.fits 33
```

StarFinder takes boxes of 9 FWHM of the stars ([psf_extract](task:psf_extract) and
[starfinder](task:starfinder) do it themselves). The same to the last bit as StarFinder's.
[skymodel](task:skymodel) is the SExtractor way, with clipped boxes.
