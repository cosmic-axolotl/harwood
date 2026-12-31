From a sequence of infrared frames to a mosaic for a quick look: takes the sky
off, divides by a flat field and lays the frames on a grid.

```console
$ harwood mosproc @frames.lis mosaic.fits 8 8
$ harwood mosproc @frames.lis mosaic.fits 8 8 --exclude "5,12-14" --raster
$ harwood mosproc @frames.lis mosaic.fits 8 8 --sky sky.fits --flat flat.fits
```

The telescope moves between frames and the sky does not, so the median of the
frames, scaled by their exposure times, is the sky. That sky over its mode is
the flat field. They are written as `mosaic.sky.fits` and `mosaic.norm.fits`.
`--exclude` leaves out of the median the frames where an object fills the field;
`--sky` and `--flat` give frames of your own, and `--no-skysubtract` and
`--no-flatten` skip each step.

`--no-delete` keeps each processed frame as `NAME.red.fits`. The rest is
[irmosaic](task:irmosaic)'s; the database is `db` and the mosaic's name.

The frames should have one exposure time. The sky has the level of the first
one, and IRAF takes it as it is off all of them; harwood does the same and warns
you.

In IRAF 2.18 mosproc stops when it has to make the sky: it asks imcombine for a
parameter, `plfile`, that no longer exists. The comparison is with IRAF's own
script without that word: 14 sessions, the same pixels in the mosaic, the sky,
the flat and the frames. The same pixels too on nine real frames of OSIRIS, at the SOAR.
