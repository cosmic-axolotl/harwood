Give one pixel a new value. The pixels about it are shown first, with their median and their mean:
a good value for a bad pixel is usually the median.

```example
title: Look at a pixel
run: harwood epix red/obj001.fits 30 40
after: reduced
output: |
  median 2415.009, mean 2459.503, sigma 707.6763, sample 9 pixels
```

```example
title: Change it
run: harwood epix red/obj001.fits 30 40 250
after: reduced
output: |
  sample 9 pixels
```

With no value it only looks. The image is changed in place, and a line of HISTORY says what the
pixel was, so that it can be put back. In an image of integers the fraction is dropped, and a
value that does not fit in its pixels is refused.

`--boxsize` is the side of the box, and `--ksigma` how far from the mean a pixel can be and still
count; 0 is Chauvenet's criterion.

For a column or many pixels, [fixpix](task:fixpix) with a mask is safer, and can be repeated.

## Against IRAF

The same text and the same pixels. IRAF writes a value that does not fit all the same, and it
comes out as another number.
