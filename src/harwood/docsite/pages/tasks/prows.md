The mean of some rows of an image, as a graph. A row has the noise of one pixel at each column; the
mean of sixteen has a quarter of it.

```console
$ harwood prows obj001.fits 500 515
$ harwood prows flat001.fits 1 1024 --wcs physical
```

The two rows count, and their order does not matter. A cosmic ray in one of the rows stays in
the mean, only smaller: if there are many, take the median with [blkavg](task:blkavg) or clean the
image first with [cosmicrays](task:cosmicrays).

The other parameters are those of [prow](task:prow). For columns there is [pcols](task:pcols).

## Against IRAF

The same graph, point by point.
