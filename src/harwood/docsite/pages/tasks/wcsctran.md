Transforms the coordinates in a text file between an image's coordinate
systems -- `logical`, `tv`, `physical`, `world` or a named one -- as IRAF's
`wcsctran`. The other columns of each line are kept as they are.

```console
$ harwood wcsctran stars.txt stars.world.txt obj001.fits --inwcs logical --outwcs world
```

`--columns` names the coordinate columns and `--units` and `--formats` say how
to read and write them (`hours`, `%12.2H`…). Lines that cannot be read are
copied through, as in IRAF. Every output line is IRAF's.
