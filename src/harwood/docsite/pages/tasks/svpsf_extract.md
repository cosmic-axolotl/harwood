A PSF for each region of the image, for a field over which it changes: the corners of a wide
camera, or adaptive optics away from the guide star. It is StarFinder's SVPSF_EXTRACT
(E. Diolaiti, 2004; IDL code from INAF, not IRAF); [starfinder](task:starfinder) and
[image_model](task:image_model) take the file it writes where they take a PSF.

```console
$ harwood svpsf_extract field.fits --psf-size 64 --nx 3 --ny 3 --satur-lev 60000 --output field.svpsf.fits
$ harwood starfinder field.fits field.svpsf.fits --output field.sf.ecsv
$ harwood svpsf_extract field.fits --psf-size 64 --nx 3 --ny 3 --satur-lev 60000 --stars field.sf.ecsv --known-psf field.svpsf.fits --output field.svpsf2.fits
```

What it does:

1. The background is estimated with boxes of `--back-box` FWHM, or read (`--background`), and
   taken out.
2. The PSF stars are the peaks higher than `--threshold` (ADU above the background; 50 sigmas
   of the noise when left out), each the maximum of its `--search-box`, and below
   `--satur-lev`; or, with `--stars`, the positions of a list. Saturated stars are left out,
   not repaired as [psf_extract](task:psf_extract) does.
3. The image is cut in `--nx` by `--ny` regions, and in each the `--nstar` brightest are
   centred to a fraction of a pixel, normalized within `--norm-rad` FWHM and combined by
   their median. `--noise-level` and `--cc-threshold` clean the wings.

The third command above is the second pass: with the stars found and the PSF they were fitted
with (`--known-psf`), each PSF star's neighbours are taken out before it is combined. Without `--background`, it is estimated
once those stars are taken out.

More regions follow the PSF more closely and leave fewer stars in each; every region needs one
at least, and a median wants 3 or more. The file is a cube, one plane for each region (x
first), with the table `REGIONS`: the pixels each covers (`x1` to `x2`, `y1` to `y2`,
1-based), its stars and its FWHM.

The PSFs are the same to the last bit as those of StarFinder 1.8.2b's IDL code run in GDL.
Three things harwood does differently:

- The bounds of the regions. IDL's leave the last pixel of each region, in x and in y, in no
  region at all, and StarFinder then fits the stars there with the PSF of another one. On the
  field of the test that moved their fluxes by up to 5 per cent. harwood's regions meet.
- `--smooth-box` is 1 (no filter) where IDL's is 3. The median makes neighbouring pixels
  equal at the top of a star, and a peak must be strictly higher than its neighbours: on the
  field of the test, the filter hid most of the bright stars.
- `--search-box` is 9, as StarFinder's documentation says; its code takes 3.
