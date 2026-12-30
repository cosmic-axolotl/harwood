Makes a fringe correction from images of blank sky.

```console
$ harwood mkfringecor blankI.fits --output FringeI.fits --flatcor --flat FlatI.fits
$ harwood ccdproc @obj.lis --flatcor --flat FlatI.fits --fringecor --fringe FringeI.fits
```

In the red, the sky's emission lines interfere inside a thin CCD and draw bands over
the image. They are added light, so they are subtracted, not divided. This task takes the
smooth part off a frame of blank sky, and what is left are the bands.

[ccdproc](task:ccdproc) subtracts them with `--fringecor`, scaled by the exposure times. The
sky's lines change during the night, and the scale may be wrong by some tens of per cent. If
bands are left, or come out reversed, set another scale in the header:

```console
$ harwood hedit FringeI.fits FRINGSCL --value 1.15 --add
```

**Stars in the input go into the result**, and from there, as holes, into every image. The
rejection only keeps them out of the smooth part. Give the median of several fields, not one
exposure: see [combine](task:combine).

The boxes must be larger than the space between the bands, or the bands themselves are smoothed
and lost. [mkskycor](task:mkskycor)'s page says how the boxes work and what differs from IRAF.
