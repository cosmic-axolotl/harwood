IRAF's `gregister`, ported: [geotran](task:geotran) with the transformation
exactly as [geomap](task:geomap) fitted it, the output on the reference's
grid. None of geotran's output-geometry parameters are offered, so the
registered image lands where the record says.

```console
$ harwood gregister igal.fits igal_g.fits --database igal.db --transforms igal.match

Transforming image igal.fits to image igal_g.fits
    Using transform igal.match in database igal.db
```

The pixels are IRAF's. `--interpolant`, `--boundary`, `--constant`,
`--fluxconserve`, `--xsample`/`--ysample` and the blocks are geotran's.
