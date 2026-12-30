IRAF's `mk1dspec`: a spectrum with a continuum and lines, or the same added to one that
exists. For a seed the pixels are IRAF's.

```example
title: A solar black body with thirty absorption lines at random
run: harwood mk1dspec star.fits --nlines 30 --seed 3
output: |
  images: 1
  lines: 30
  -> star.fits
```

A new spectrum has `--ncols` pixels from `--wstart` to `--wend`; one that has a dispersion
keeps it. `--naps` makes an image of several, a line each, and `--ap` says which line is
written. The continuum starts at `--continuum`, rises by `--slope` a pixel, and follows a black
body of `--temperature`, by wavelength or, with `--fnu`, by frequency; 0 is no black body.

A line of the file in `--lines` is a wavelength, a peak over the continuum (negative absorbs), a
profile, and its widths at half maximum in Angstroms:

```
4861.3 -0.6
5015.7 0.8 lorentzian 8
5875.6 -0.4 voigt 10 6
```

What is missing comes from `--peak` (at random up to it), `--profile`, `--gfwhm` and `--lfwhm`.
A file that is not there gets the random lines, `--nlines` of them, so the answer is kept.
`mkexamples$henear2.dat`, `mkexamples$henear1.dat` and `mkexamples$ecthorium.dat` are IRAF's lists of
arc lines, and come with harwood. `--rv` moves the lines and the black body, in km/s, or as a
redshift with `--z`.

IRAF divides the slope of a redshifted black body by a step in the wrong units, and the
spectrum runs away; here the slope is the one asked for. Random lines also leave their
profile, widths and seed in the header, as IRAF means to and does not. The lines are placed
as in a linear dispersion: with another, this is said.

[mk2dspec](task:mk2dspec) puts the spectra into a frame, and [mknoise](task:mknoise) adds the
noise.
