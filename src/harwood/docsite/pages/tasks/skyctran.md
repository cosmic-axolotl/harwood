Transforms celestial coordinates from one system to another -- FK4, FK5,
ICRS, apparent, ecliptic, galactic, supergalactic, or an image's WCS -- with
proper motion, parallax and radial velocity when the columns are given, as
IRAF's `skyctran`.

```console
$ harwood skyctran stars.b1950.txt --output stars.j2000.txt --insystem "b1950" --outsystem "j2000"
```

`--input grid` writes a grid of positions (`--ilngmin`, `--nilng`…) rather than
reading a file. `--no-transform` appends the converted coordinates to each line
rather than replacing the input columns. Every line is IRAF's, the SLALIB routines included. The cursor input
(`imcursor`) is not there.
