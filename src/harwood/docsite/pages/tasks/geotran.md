IRAF's `geotran`, ported: each output pixel is the input interpolated where
the transformation [geomap](task:geomap) fitted puts it. With `--database`
and `--transforms` the record is read; without, the transformation is
`--xmag`, `--xrotation`, `--xshift` and their y twins.

```console
$ harwood geotran igal.fits igal_r.fits --database igal.db --transforms igal.match

Transforming image igal.fits to image igal_r.fits
    Using transform igal.match in database igal.db
```

The pixels and the header are IRAF's, the WCS moved with them.

- `--interpolant`: nearest, linear, poly3, poly5, spline3, sinc, lsinc,
  drizzle; `--boundary` and `--constant` for the pixels from outside.
- `--fluxconserve` multiplies by the Jacobian, so the total counts survive a
  change of scale.
- `--geometry linear` applies only the shift, scales and rotation of the
  record; `geometric` adds the distortion surface.
- `--xsample`/`--ysample` evaluate the surfaces on a coarser grid and
  interpolate between, as IRAF does for speed; `--nxblock`/`--nyblock` are
  the blocks of output written at a time.
- `--ncols`, `--nlines`, `--xmin`..`--ymax`, `--xscale`, `--yscale` set the
  output grid; empty, the record's range at one pixel per pixel.
