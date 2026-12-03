StarFinder's Gaussian noise of an image, from the image itself, as XNoise_StDev finds it: the
noise [starfinder](task:starfinder) measures its thresholds in.

```console
$ harwood gauss_noise_std field.fits
$ harwood gauss_noise_std field.fits --output field.noise.fits --gain 2
```

The image less its median in `--patch` x `--patch` pixels (the stars and the smooth
background gone), the points beyond `--n-std` sigmas dropped, and the histogram binned finer,
doubling, until its half width at half maximum spans 5 bins on each side; a Gaussian is fitted
to it (`--nterms 4` to `6` add a constant, a slope and a curvature under it). Its sigma is
the noise.

`--output` writes the noise of each pixel as XNoise does: that sigma, or with `--gain` (and
`--nexp`, `--average`) the photon noise of each pixel added in quadrature.

The histogram is the same as StarFinder's to the last bit; the Gaussian is fitted to its
least squares minimum, which IDL's GAUSSFIT stops a little short of, so the sigma agrees to
1e-5.
