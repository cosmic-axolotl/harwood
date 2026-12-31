A column of an image, as a graph. Across a long slit spectrum it is the profile of the objects in the
slit; in a detector it shows whether a column is bad from some line on.

```console
$ harwood pcol obj001.fits 512
$ harwood pcol slit.fits 900 --logy --round
$ harwood pcol slit.fits 1400 --append
```

- `--append` draws over the last graph, in its axes.
- `--wcs physical` counts the lines in the image a section was cut from, and `--wcs world` has the
  header's coordinates.
- `--round` takes the axes out to round numbers.

The rest is as in [prow](task:prow). [pcols](task:pcols) takes the mean of some columns.

## Against IRAF

The window, the labels and every point of the graph are IRAF's.
