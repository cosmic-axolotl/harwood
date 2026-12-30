For images of nebulae, where filaments are as thin as cosmic rays and
[crmedian](task:crmedian) would take them. It begins as crmedian does, and then asks a second
question: is there fine structure here?

```example
title: The same frame, with a second look
run: harwood crnebula red/obj001.fits clean.fits --crmask thin.fits --var0 6.25 --var1 0.5
after: reduced
output: |
  -> clean.fits
  -> thin.fits
```

The answer comes from two medians. One is of a box of `--mbox` pixels; the other, of a ring
from `--rin` to `--rout` that leaves the centre out. On a smooth sky, or on a cosmic ray, both
say the same. On a filament or a star the box follows it and the ring does not. Where they
differ by more than `--sigrmed` sigmas nothing is touched.

The table printed has both: the pixels taken for cosmic rays, and those over `--sigmed` that
were left alone as fine structure. A cosmic ray on a filament is among these.

`--rin` should be a little more than a cosmic ray's radius, and `--rout` about the size of the
box. `--residual` and `--rmedresid` write the two images the limits are applied to, in sigmas:
save them the first time, and blink them against the frame.

The noise model is [crmedian](task:crmedian)'s, but `--var0` is 1 unless given, as in IRAF. With
the three at 0 the sigma is measured in the image.

## Against IRAF

Pixels, residuals and masks are IRAF 2.18's for real images, a frame of M92 included. For the
others IRAF does not work: of an image of integers, or of a double one, its output is 0 in
every pixel that was not a cosmic ray. Here it is the image. With integers its sigma and its
residual lose their fractions too, and a few pixels of the mask change.
