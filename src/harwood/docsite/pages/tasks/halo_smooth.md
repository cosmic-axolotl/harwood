StarFinder's smoothing of the halo of a PSF, as XPsf_Smooth does it: beyond `--radius` from
the peak, each pixel is replaced with the median of a box that widens with the distance, in
radius (`--r-width`, growing as the distance to the power `--r-exp`) and in azimuth
(`--a-width` degrees, growing with `--a-exp`).

```console
$ harwood halo_smooth field.psf.fits field.psf.smooth.fits
$ harwood halo_smooth field.psf.fits field.psf.smooth.fits --radius 20 --pad
```

`--normalize` brings the PSF back to a total of 1, as XStarFinder does after it.

The window's defaults: the radius a quarter of the PSF's side, the radial width half of it.
The noise of the wings of a PSF from a few stars goes, and its core stays as it is. The same
to the last bit as StarFinder's.
