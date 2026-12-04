IRAF's `nstar`, ported: each group of a [group](task:group) file fitted at
once with the PSF -- every star's brightness and, with `--recenter`, its
position. The pixels are weighted by their noise and, after the third
iteration, by how far they stray. A star that fades below the noise, or
merges with a neighbour (`--mergerad`), is dropped and the group fitted
again without it.

```console
$ harwood nstar m92010.fits m92010.grp m92010.psf.fits m92010.nst --psfrad 9 --fitrad 2.5
Group:    1 contains  1 stars
	Star 1     has been deleted because it is too faint
	ID:     1  XCEN:    38.36  YCEN:     2.12  MAG:    INDEF
Group:    2 contains  1 stars
	ID:     2  XCEN:   202.90  YCEN:     3.11  MAG:    19.41
...
```

Groups larger than `--maxgroup` are not fitted, as in IRAF; the stars it
could not fit go to `rejfile` when one is given.
