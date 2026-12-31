Puts together the parts that [quadsplit](task:quadsplit) made. It is given the root of
their names, `obj` for `obj.11.fits`, `obj.12.fits` and the others:

```console
$ harwood quadsplit obj.fits --output part
$ harwood quadjoin part --output obj_joined.fits
```

The header says where each amplifier's part is in the new image, so [quadproc](task:quadproc),
[quadsections](task:quadsections) and [quadscale](task:quadscale) go on working. When the parts
were corrected by [ccdproc](task:ccdproc), the level subtracted from each stays in the header, in
`OVERSC11` and so on.

The parts are deleted once the image is written; `--no-delete` keeps them. With a part missing
nothing is written and nothing is deleted.

## Against IRAF

The same pixels and headers. Without `--output` IRAF writes over the image the parts came from.
Here that has to be asked for, with `--inplace`, or with `--backup B` to keep the original as
`Bobj.fits`. When there are no parts at all IRAF stops with "integer divide by zero".
