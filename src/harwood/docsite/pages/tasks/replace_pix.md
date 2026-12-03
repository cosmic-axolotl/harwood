StarFinder's bad pixels replaced, as XReplace_Pix does it: each with the median of the good
pixels in a box of `--boxsize` about it, the box widened by 2 until it holds `--ngood-min` of
them.

```console
$ harwood replace_pix field.fits field.fixed.fits
$ harwood replace_pix field.fits field.fixed.fits --pixels bad.coo
$ harwood replace_pix field.fits field.fixed.fits --mask bad.fits
```

The bad pixels: a 1-based list, `--pixels`; a mask, `--mask`, whose pixels other than 0 are
bad; or, left out, those the DQ flags and those that are not finite. The same to the last bit
as StarFinder's. IRAF's [fixpix](task:fixpix) interpolates along a line or column instead.
