StarFinder's window, XStarFinder, as a tab of harwood's: one image, and the steps of its
photometry in four blocks beside it, in the order the work goes. It keeps what each step gave
for the next. Each button runs one of the package's tasks, which appears at the `hw>` prompt
as if it had been typed.

```console
$ harwood xstarfinder field.fits
$ harwood xstarfinder field.fits --psf field.psf.fits
$ harwood xstarfinder field.fits --stars psfstars.coo --output night1
```

**1 · Image.** *Noise* makes the noise of each pixel ([gauss_noise_std](task:gauss_noise_std));
without it starfinder takes it from the image. *Bad pixels* replaces those the DQ flags
([replace_pix](task:replace_pix)).

**2 · PSF.** Click on the stars that will make it. A click goes to the brightest pixel near
it; a second click on a star lets it go. Each is shown close up, as XPsf_Extract does, with ⚠
when it is saturated or its box goes over the edge; a click there lets it go too. Choose
*Secondary sources* and the clicks mark the neighbours to take out. *Extract* runs
[psf_extract](task:psf_extract), with the saturated stars repaired when *Saturation* is given
(the image repaired is the one used from then on). *Smooth the halo*
([halo_smooth](task:halo_smooth)) and *Cut the support* ([image_support](task:image_support))
work on the PSF there is. *Regions* `2 x 2` makes a PSF for each region
([svpsf_extract](task:svpsf_extract)).

**3 · Astrometry and photometry.** *Find the stars* runs [starfinder](task:starfinder), and
the stars found are marked over the image. Extract the PSF again then: the neighbours of its
stars are known, and are taken out. Two rounds are usually enough.

**4 · Compare lists.** *List 2* is the table of another image of the field. With two or more
*Reference stars* chosen, *Match the frames* turns and moves it onto this one
([match_coord](task:match_coord)). *Common stars* pairs them
([compare_lists](task:compare_lists)), and *Colour-magnitude* plots mag1 against
mag1 - mag2, the bright stars at the top.

The list over the image, or the keys, show what there is:

| key | |
|---|---|
| `1` `2` `3` | the image, the PSF, the background |
| `4` `5` `6` | the detected stars, the synthetic field, the residual |
| `m` | show or hide the stars found |
| `p` `s` `r` | the star at the cursor to the PSF's, the secondary or the reference list |
| `d` | let go the nearest star chosen |
| `Z` | the whole image |

The residual is what says whether the PSF is good: a ring or a hole at every bright star is a
PSF that is not the image's.

The results go to `--output`, or to `output/hrwd_xstarfinder_<date>`, made with the first of
them. XStarFinder writes each over the one before; here they are numbered (`field.psf1.fits`,
`field.psf2.fits`), and *Load...* goes back to any. The window's session keeps the tab, with its
stars chosen and values. Closing the tab leaves the files.
