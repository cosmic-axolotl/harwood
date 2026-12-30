IRAF's `gallist`: positions, magnitudes, sizes and shapes of artificial galaxies, one a line,
ready for `mkobjects`. For a seed the lines are IRAF's own.

```example
title: A cluster of a hundred galaxies, most of them elliptical
run: harwood gallist cluster.txt 100 --spatial hubble --luminosity schecter --egalmix 0.8
output: |
  galaxies: 100
  elliptical: 88
  -> cluster.txt
```

`--spatial` is `uniform`, `hubble` around `--xcenter` and `--ycenter`, or `file`, as in
[starlist](task:starlist). `--luminosity` is `uniform`, `powlaw`, `schecter` with `--alpha`, `--mstar`
and `--mzero`, or `file`.

`--egalmix` is the fraction of ellipticals, `devauc` in the list; the others are spirals,
`expdisk`. An elliptical has an axial ratio from `--ar` to 1; a spiral is a disc seen from any
side, and loses up to `--absorption` magnitudes edge on, so it can be fainter than `--maxmag`.
`--eradius` is the radius with half the light of an elliptical of `--minmag`, and `--sradius` a
spiral's over it. Fainter galaxies are smaller: with `powlaw` because they are farther, with
`--z` the redshift of the brightest, and else by Holmberg's relation.

A list is added to the end of a file that is there, so galaxies and stars can share one.
IRAF's interactive plots are not here.
