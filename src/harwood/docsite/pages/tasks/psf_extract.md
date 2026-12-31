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

Left without `--known-background`, the background is estimated once the known stars are taken
out of the image. Estimated with them in, it is too high, and since the neighbours are gone when
the stars are combined, the PSF is left negative around its core. The PSF is divided by the total
of its box, so the fluxes come out too faint, and with a large box the PSF comes out upside down.
XStarFinder has no such case: it always goes on with the background starfinder left.

A PSF that is still negative outwards gets a warning with the radius to cut it at, which
[image_support](task:image_support) does:

```console
$ harwood image_support field.psf.fits field.cut.psf.fits --radius 43 --normalize
```

On NACO's image of the Galactic Centre of 2006 April 29 (adaptive optics, FWHM 3.6 pixels, a
halo tens of pixels wide), the magnitudes came out 1.15 too faint with the stars left in the
background and 0.12 without them, against the stars Schödel et al. (2010, A&A 511, A18) print
around Sgr A*. In crowded images with adaptive optics, compare the PSF's total within a few radii
before trusting an absolute flux: the halo carries a good part of the light.

The PSF is normalized to a total of 1; its FWHM is in the header (`PSFFWHM`). Coordinates
are 1-based, as daofind and DS9 write them. [halo_smooth](task:halo_smooth) smooths its
wings, and [starfinder](task:starfinder) uses it.

The background, the PSF and the repair are the same to the last bit as StarFinder's own IDL
code run in GDL, on a field made for the test with saturated stars and neighbours.
