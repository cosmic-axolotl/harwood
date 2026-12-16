Fits an image's plate solution from stars whose pixel positions and sky
positions are both known, as IRAF's `ccmap`: the stars are projected about a
reference point (`--refpoint`), and a linear transformation (`--fitgeometry`),
plus higher-order surfaces (`--function`, `--xxorder`…), is fitted between
pixels and standard coordinates, with `--reject` sigma clipping.

```console
$ harwood ccmap matched.txt plate.db --images obj001.fits --update
```

The solution goes to a database (`plate.db`) under the image's name, and
`--update` writes it into the image's header as a WCS (TAN, or TNX with the
higher-order terms). [ccsetwcs](task:ccsetwcs) installs a stored solution
later, and [cctran](task:cctran) and [ccstd](task:ccstd) use it. The fit, the
residuals, the database and the header are IRAF's. IRAF's interactive
graphical fitting is not there.
