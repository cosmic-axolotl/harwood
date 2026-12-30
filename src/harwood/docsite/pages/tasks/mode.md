Replaces each pixel by the mode of a window around it, the value most of its pixels are near,
estimated as 3 x median - 2 x mean.

```example
title: The sky under a field of stars
run: harwood mode red/obj001.fits sky.fits 15 15
after: reduced
output: |
  15x15 Box modal filter red/obj001.fits to sky.fits
  -> sky.fits
```

In a window with a few faint stars the median is a little over the sky, and the mean more. The
mode goes the other way by as much, and lands nearer the sky: that is what this filter is for.

It holds while the stars are a small correction. Beside a bright one the mean runs away and the
mode with it: the sky of that frame is 290 counts, and next to its brightest star the mode is
-2147. Leave the stars out with `--zhireject`:

```example
title: Without the bright pixels
run: harwood mode red/obj001.fits sky2.fits 15 15 --zhireject 400
after: reduced
output: |
  excluded from the modal filter
  -> sky2.fits
```

or use the [median](task:median), which no star can move so far.

The window, the limits and the boundary are [median](task:median)'s: an even side is made odd.
[fmode](task:fmode) is faster for large windows, and [rmode](task:rmode) uses a ring. The output
has the input's pixel type. The pixels are IRAF 2.18's.
