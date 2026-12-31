StarFinder's search of a crowded stellar field, as its window XStarFinder runs it: the stars
found, one by one from the brightest, and fitted with the PSF of the image (Diolaiti et al.
2000, A&AS 147, 335). It is IDL code by E. Diolaiti and L. Schreiber (INAF), not IRAF; harwood
carries it with its names.

```console
$ harwood starfinder field.fits field.psf.fits --noise field.noise.fits --output field.sf.ecsv
$ harwood starfinder field.fits field.psf.fits --gain 2 --deblend --deblost --residual field.res.fits
```

What it does, as StarFinder 1.8.2b does it:

1. The noise of each pixel: `--noise`, an image ([gauss_noise_std](task:gauss_noise_std)
   makes it); left out, the Gaussian noise of the image from its histogram, with the photon
   noise of each pixel when `--gain` is given.
2. The background, with boxes of `--back-box` FWHM of the PSF (`--sky-median` filters
   instead; `--back-box 0` estimates none).
3. The maxima above each `--threshold` (in noise sigmas with `--rel-threshold`, the window's
   default; one search each, `3,3`), from the brightest. Each is compared with the PSF: it is
   a star when the correlation, at the best of `--correl-mag` offsets a pixel, reaches
   `--min-correlation`. It is fitted at once with its neighbours, the PSF and a slanting plane
   (`--no-slant` keeps the background as it is) in a box of 2 FWHM, and added to the stars;
   two closer than `--min-distance` are one.
4. All the stars are fitted again, and the search done again on the image less them
   (`--n-iter` times).
5. With `--deblend`, a star whose residual looks like more than one is split and the
   components fitted; with `--deblost`, the stars lost in the halos of brighter ones are
   looked for again.

The table has the 1-based x and y, the flux, their errors, the magnitude (`--zmag`) and the
correlation (-1: a star split from a blend). `--stars-image` writes the stars as a synthetic
field, `--residual` the image less the stars and the background. Pixels the DQ flags, and
those that are not finite, are left out of the fits.

Held to StarFinder's own IDL code run in GDL: the same stars, in the same order, positions
within 2e-5 pixel and fluxes within 3e-7, in drawn fields and in a real one of M92. There, the
185 stars it shares with [allstar](task:allstar) have the same magnitudes within the errors. One thing harwood does differently: since
StarFinder's list of stars became a structure of arrays (September 2024), its deblending fits
the brightest star of the field where the new component of a blend should be, so that no
blend is ever split; harwood splits them, as the code means to.

[xstarfinder](task:xstarfinder) does all this by clicks, in a tab of the window.

A PSF that varies over the field: give [svpsf_extract](task:svpsf_extract)'s file instead of
one PSF (StarFinder's SV_PAR). Each star is then searched, compared and fitted with the PSF of
the region it is in; the boxes and the background's `--back-box` follow the PSFs' FWHMs.

A field of 1024 x 1024 with 6500 stars takes about a minute with numba (`harwood[fast]`) and twice
that without it. The stars are the same, to the last bit.
