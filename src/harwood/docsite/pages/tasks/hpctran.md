Converts between the rows of a HEALPix map and positions on the sky, as
IRAF's `hpctran`: `ang2row` gives the row (1-based) for `--lng` and `--lat`,
and `row2ang` gives the centre of a row. The map is nested or ring ordered
(`--maptype`), with 12 nside² rows.

```console
$ harwood hpctran --lng 150.125 --lat 2.3333 --nside 512
```

`--cunits` reads and writes the coordinates in degrees, in radians, or with
the longitude in hours. Rows and positions are IRAF's to the last digit,
single precision where IRAF's is.
