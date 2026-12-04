IRAF's `setimpars`, ported: one set of photometry parameters per image, kept
beside it in `<image>.pars`. The FWHM, the sky, the noise and the PSF radii
of one frame are not those of the next, and a reduction picked up later
starts where it stopped.

```console
$ harwood setimpars m92010.fits no yes
Setting parameters for image m92010.fits ...
...
Creating image parameter file m92010.pars ...
```

- `restore` (yes) reads `<image>.pars`, or `--parfile`, and puts its values
  in force: in `harwood.yaml`, under `params.daophot` for the daophot tasks
  and under `params.daofind` and `params.phot` for the apphot ones;
- `update` (yes) writes the values in force back to `<image>.pars`;
- `--datapars`, `--daopars` and the others read single IRAF `.par` files;
  `--unlearn` returns all six psets to IRAF's defaults.

The file is IRAF's, written as `dparam` writes it: written by either, read
by both. Values no harwood task has are reported, not silently dropped.
