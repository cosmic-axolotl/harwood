[rmedian](task:rmedian) with the mode in place of the median: 3 x median - 2 x mean of a ring
around each pixel.

```example
title: The sky around each pixel
run: harwood rmode red/obj001.fits sky.fits 5 8 --zhireject 400
after: reduced
output: |
  Ring rin=5.0 rout=8.0 modal filter red/obj001.fits to sky.fits
  -> sky.fits
```

In a crowded field the ring has faint stars, and its median is over the sky; the mode corrects
for it. With a bright star in the ring it corrects far too much, down to -3212 counts in that
frame: `--zhireject` leaves those pixels out, or use [rmedian](task:rmedian).

The ring is [rmedian](task:rmedian)'s, and what is said of the mode in [mode](task:mode) is true
here. The pixels are IRAF 2.18's.
