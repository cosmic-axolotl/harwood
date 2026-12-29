[iralign](task:iralign), and then the levels, matched along each row of the grid
and then across the rows.

```console
$ harwood irmatch2d mosaic.fits matched.fits mosaic.db stars.crd
$ harwood irmatch2d mosaic.fits matched.fits mosaic.db stars.crd --nxrsub 6 --nyrsub 5
```

Along a row each frame gets the difference of its median and its neighbour's in
the piece of sky they share, in the order they were taken. Then each column of
frames is matched in the same way, from the first row up. With frames placed by
columns it is the other way about.

The options are [irmatch1d](task:irmatch1d)'s, and so is what differs from IRAF's
levels. One more thing does: with `--raster` and more than three rows, IRAF loses
its place from the fourth row on, and matches frames that are not neighbours.
