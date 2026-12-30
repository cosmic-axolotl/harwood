Takes the cosmic rays of a mask out of an image, by a straight line between the good pixels on
either side of each, along its narrowest side.

```example
title: Find, make wider, fix
run:
  - harwood crmedian red/obj001.fits "" --crmask hits.fits --var0 6.25 --var1 0.5
  - harwood crgrow hits.fits wide.fits --radius 1
  - harwood crfix red/obj001.fits fixed.fits wide.fits
after: reduced
output: |
  -> fixed.fits
```

It is [fixpix](task:fixpix) on a copy of the image. The image's own name as output changes it
in place.

The mask is not 0 at a cosmic ray. It can be an image, a pixel list (`.pl`), a text file with
the pixels, or `BPM`, the one the image names in that keyword. `DQ` is harwood's: the pixels
the image's own DQ flags, those [cosmicrays](task:cosmicrays) found with `--no-clean` among
them. One mask serves all the images, or give one for each.

A pixel that was fixed is not a measurement. It is flagged in the DQ, and
[imcombine](task:imcombine) leaves it out: with several exposures, that is better than any
interpolation.

The pixels are IRAF 2.18's, for real and integer images.
