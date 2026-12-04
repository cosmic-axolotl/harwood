IRAF's `wcscopy`, ported: the world coordinate system of a reference image
written into other images, which keep their pixels. Use it after a
registration that left the output on the reference's grid, or to give a
frame the WCS of its twin.

```console
$ harwood wcscopy wc.fits rfk5.fits
Copying wcs from image rfk5.fits to image wc.fits
```

The cards are IRAF's, as `mw_saveim` writes them: the old WCS removed, the
reference's written with its axes, CD matrix, LTV/LTM and WAT cards. One
reference serves all the images, or give one per image.
