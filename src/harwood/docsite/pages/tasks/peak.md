IRAF's `peak`, ported: each star of a photometry list fitted on its own with
the PSF within `--fitrad` -- its brightness and, with `--recenter`, its
position, and with `--fitsky` its sky. The pixels are weighted by their
expected noise (photons, read noise, `--flaterr`, `--proferr`) and, once
the fit settles, down-weighted the more they stray (`--clipexp`,
`--cliprange`).

```console
$ harwood peak m92010.fits m92010.mag m92010.psf.fits m92010.pk --psfrad 9 --fitrad 2.5
...
Star:   405 X:    86.43 Y:   505.95 Mag:    21.69 Sky:    41.55
	FIT:  Star:   405 X:    86.36 Y:   505.99 Mag:    20.13 Sky =   41.55
```

Neighbours are not fitted: peak suits isolated stars. For a crowded field,
[nstar](task:nstar) fits groups and [allstar](task:allstar) fits everything.
The stars that could not be fitted go to `rejfile` when you give one.
