Averages, or sums, blocks of pixels: binning, done after the readout.

```console
$ harwood blkavg m92.fits binned.fits 2 2
$ harwood blkavg m92.fits counts.fits 4 4 --option sum
```

`--b1` is the block along the columns, `--b2` along the lines, `--b3` along the
bands of a cube, up to `--b7`. A block of 1 leaves its axis alone, and one longer
than the axis takes all of it. When the size is not a multiple of the block, the
last block is cut short: its mean is that of the pixels it has, its sum is lower.

The average keeps the level of the sky and lowers its noise; the sum keeps the
counts of a star. Binning on the detector pays the read noise once per block,
and binning afterwards pays it once per pixel.

## Pixel types

IRAF writes the input's type. For integers it cuts the average to a whole
number, about half a count low, and a sum that does not fit wraps round: in 16
bits, 119851 becomes 54315. harwood writes the average of integers as `real` and
their sum as `int`, or `double` when that is not enough. `--pixtype ""` gives
IRAF's numbers, and stops if a sum does not fit.

## What goes along

The world coordinates are scaled with the pixels. The variance becomes that of
the average or of the sum, and a block has the flags of all its pixels: a bad
pixel spoils its block, so mend it first, with [fixpix](task:fixpix).

IRAF 2.18 ran every pixel type, a line, a cube and blocks larger than the image,
and M92 and a Skinakas frame: the same pixels bit for bit, and the same world
system. [blkrep](task:blkrep) does the opposite.
