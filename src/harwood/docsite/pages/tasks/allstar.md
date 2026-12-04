IRAF's `allstar`, ported: all the stars of a photometry list fitted together
with the PSF, regrouped at every iteration. A star whose fit has settled is
subtracted from the image and leaves, so the groups shrink as the fit goes;
with `--fitsky` the sky is measured again on the image with the stars
removed. It is the task for a crowded field: no [group](task:group) file is
needed, and no group is too big.

```console
$ harwood allstar m92010.fits m92010.mag m92010.psf.fits m92010.als m92010.arj m92010.sub --psfrad 9 --fitrad 2.5
NITER = 1
...
FITTING:   ID:    93  XCEN:   242.47  YCEN:   112.59  MAG:    20.16
```

It writes three things: the fitted stars (`.als`), the rejected ones
(`.arj`; give `none` to keep them in the `.als`, as IRAF does) and the
image with every fitted star subtracted -- the first thing to look at, since
what is left shows where the PSF or the list fell short.
