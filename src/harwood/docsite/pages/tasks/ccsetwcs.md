Installs a plate solution in an image header as its celestial WCS, as IRAF's
`ccsetwcs`. The solution comes from a [ccmap](task:ccmap) database, or is
given by the reference point, scales and rotations directly.

```console
$ harwood ccsetwcs obj001.fits --database plate.db --solutions obj001.fits
```

`--transpose` swaps the axes. Without `--update` it only shows the WCS it
would write. The header keywords, TNX terms included, are IRAF's.
