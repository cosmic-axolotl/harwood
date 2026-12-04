IRAF's `seepsf`, ported: the PSF that [psf](task:psf) made, evaluated on an
image you can look at -- the analytic function integrated over each pixel
plus the lookup tables interpolated, scaled to `--magnitude` (left empty,
the PSF's own). For a PSF that varies over the frame, `--xpsf` and
`--ypsf` say where on the frame to evaluate it.

```console
$ harwood seepsf m92010.psf.fits see.fits
  size: 19
  peak: 7992.33447265625
  -> see.fits
```

`--dimension` sets the image's size; by default it is the PSF's own,
`2 psfrad + 1`. The pixels are IRAF's.
