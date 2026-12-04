IRAF's `pstselect`, ported: from a photometry list -- [phot](task:phot)'s
`.mag` -- it picks the stars good enough to build the PSF from and writes
them to a `.pst` file for [psf](task:psf). The stars go brightest first,
and one is kept only if:

- no brighter star lies within `psfrad + fitrad + 2` pixels of it;
- none of its pixels within `--fitrad` is below `datamin`, nor above
  `datamax` unless `--saturated` allows saturated stars;
- it is not too near the edge for the PSF radius.

A neighbour inside the PSF radius would be averaged into the PSF as if it
were part of the star's wing, so the test is strict on purpose.
`--maxnpsf` (25, as in IRAF) caps the list.

```console
$ harwood pstselect m92010.fits m92010.mag m92010.pst --maxnpsf 10 --psfrad 9 --fitrad 2.5
Star 339 has been added to the PSF star list
	X:  104.39 Y:  425.70  Mag:  14.807  Dmin: 26.04502  Dmax: 1072.601
...
Total of 10 PSF stars selected
```

The messages and the file are IRAF's, number for number. When no star
qualifies, harwood says why and what to loosen: a smaller `--psfrad` or
`--fitrad`, or a `datamin`/`datamax` that fits the image.
