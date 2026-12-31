Takes an image apart, one image for each amplifier that read it. They are named for their
amplifiers: `obj.11.fits`, `obj.12.fits`, `obj.21.fits` and `obj.22.fits`.

```console
$ harwood quadsplit obj.fits
$ harwood quadsplit obj.fits --output parts/obj
```

Each part is an image as if one amplifier had read all of it, with its own `DATASEC`, `TRIMSEC`,
`BIASSEC` and `CCDSEC`, so any task can work on it. [quadjoin](task:quadjoin) puts them together
again. The pixels keep their type, and the uncertainty and the quality go along when the image has
them.

To correct the overscan and trim there is no need to split: [quadproc](task:quadproc) does it all.

## Against IRAF

The same pixels and headers. In an older header with one amplifier, IRAF does not cut the right
margin that `TRIMSEC` leaves out, though it cuts the other three; here it is cut.

`--no-clobber` stops before writing anything when one of the parts is already there.
