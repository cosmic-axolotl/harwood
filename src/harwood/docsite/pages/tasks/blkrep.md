Repeats each pixel into a block, which enlarges an image without interpolating.

```console
$ harwood blkrep m92.fits big.fits 2 2
$ harwood blkrep profile.fits wide.fits 1 50
```

`--b1` is how many times each pixel is repeated along the columns, `--b2` along
the lines, and so on up to `--b7`. The pixel type is the input's.

Use it to give a binned frame the size of an unbinned one, or to turn a line
into an image that can be displayed. The values stay the same, so the counts of
a star are multiplied by the size of the block. To keep them, or to have a
smooth result, use [magnify](task:magnify).

[blkavg](task:blkavg) with the same blocks gives the original image back.

The world coordinates are scaled with the pixels, and the variance and the
flags are repeated too. The copies are not new measurements: their noise is the
same number, repeated, and averaging them does not lower it.

IRAF 2.18 ran every pixel type, a line and a cube, and M92 and a Skinakas
frame: the same pixels and the same world system.
