[iralign](task:iralign), and then the levels: each frame gets the constant that
puts it level with the one taken before it.

```console
$ harwood irmatch1d mosaic.fits matched.fits mosaic.db stars.crd
$ harwood irmatch1d mosaic.fits matched.fits mosaic.db stars.crd --match "1-3,5-9"
```

The constant is the difference of the medians of the two frames in the piece of
sky they share. It goes from frame to frame in the order they were taken, and at
the start of each row from the first frame of the row before; with a raster it
follows the raster. Small errors add up along the way.
[irmatch2d](task:irmatch2d) also matches across the rows, and is the usual
choice.

`--match` names the frames to change, by the order they were placed. The ones
left out keep their level, and the others are matched through them. With
`--alignment file` the constants are the third number of each line, and
`--match` is not used.

IRAF compares the two medians in pieces of sky that are as far apart as the gap
irmosaic left between the frames, one pixel by default. On an empty sky it makes
no difference. In the crowded field of the tests, on a grid of 3 x 3 with a gap
of one pixel, IRAF's levels are up to 28 counts wrong and harwood's 2. With that mistake put back
the numbers are IRAF's.

IRAF also stops matching a row whose first frame is left out of `--match`.
