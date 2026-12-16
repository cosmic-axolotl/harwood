Reads or changes one parameter of an image's WCS -- `crval`, `crpix`, `cd`,
`ltv`, `ltm`, `wtype`, `axtype`, `units`, `label`, `format` -- on the axes
given, in the system named by `--wcs` (world, physical or a named one), as
IRAF's `wcsedit`.

```console
$ harwood wcsedit obj001.fits crval 150.125 --wcs world --axes1 1
```

`--interactive` reads IRAF's colon commands (`:show`, `:crval 1 150.1`…) from
a commands file, rather than from the terminal. A system that is not found
leaves the image alone. Every header it writes is IRAF's, checked against
IRAF 2.18 case by case.
