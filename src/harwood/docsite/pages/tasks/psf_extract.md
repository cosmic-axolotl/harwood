StarFinder's PSF from the stars of the image, as its window XPsf_Extract makes it. StarFinder
(Diolaiti et al. 2000, A&AS 147, 335) is IDL code by E. Diolaiti and L. Schreiber (INAF,
Bologna), not IRAF: it was written for adaptive optics images and does well wherever the
stars crowd. harwood carries it routine by routine, with its names.

```console
$ harwood psf_extract field.fits psfstars.coo --psf-size 64 --output field.psf.fits
$ harwood psf_extract field.fits psfstars.coo --psf-size 64 --upper-level 59999 --secondary near.coo
```

What it does, as StarFinder 1.8.2b does it:

1. Each star of the list is moved to the brightest pixel within `--boxsize` pixels, as a
   click in XPsf_Extract is (a saturated one stays where it is), repeats are dropped and the
   brightest comes first. `--boxsize 0` takes them where they are.
2. The background is estimated with boxes of `--back-box` times the FWHM of the brightest
   unsaturated star ([image_background](task:image_background)) and taken out.
3. Each star's box of `--psf-size` pixels is centred to a fraction of a pixel, normalized to
   its total within `--norm-rad` FWHM of the peak and combined with the others pixel by pixel
   (`--combine median`, `minimum` or `mean`).
4. With `--secondary`, the sources near the PSF stars are fitted with that PSF in boxes of
   `--n-fwhm-fit` FWHM and taken out, and the PSF made again; twice.
5. With `--upper-level`, each star whose peak is at it or above has its core replaced with
   the PSF, placed where it correlates best with the unsaturated wings (`--n-fwhm-match`,
   `--mag-fac` offsets a pixel) and scaled to them; the stars repaired join the PSF with their
   saturated pixels left out. `--repaired` writes the image as it is then.

Once [starfinder](task:starfinder) has found the stars of the image, the PSF can be made again
with the neighbours of each PSF star taken out: `--known` its table, `--known-psf` the PSF it
used and `--known-background` the background it wrote. This is what XStarFinder does when the
PSF is extracted for the second time.

```console
$ harwood psf_extract field.fits psfstars.coo --psf-size 64 --known field.sf.ecsv --known-psf field.psf.fits
```

The PSF is normalized to a total of 1; its FWHM is in the header (`PSFFWHM`). Coordinates
are 1-based, as daofind and DS9 write them. [halo_smooth](task:halo_smooth) smooths its
wings, and [starfinder](task:starfinder) uses it.

The background, the PSF and the repair are the same to the last bit as StarFinder's own IDL
code run in GDL, on a field made for the test with saturated stars and neighbours.
