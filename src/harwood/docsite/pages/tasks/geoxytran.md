IRAF's `geoxytran`, ported: the transformation [geomap](task:geomap) fitted,
applied to a list of positions instead of an image. `--direction forward`
takes reference coordinates to input coordinates, `backward` the other way
(solved iteratively, as IRAF does).

```console
$ cat pts.txt
10 10
30 25
$ harwood geoxytran pts.txt --output pts.out --database igal.db --transforms igal.match
$ cat pts.out
 19.7863 48.03366
30.59177 25.48945
```

The numbers and the formats are IRAF's.

- `--xcolumn`/`--ycolumn` say where x and y are; the other columns, comments
  and blank lines pass through as they were.
- `--geometry linear` uses only the linear part of the record.
- Without a database, `--xmag`, `--xrotation`, `--xin`, `--xout`, `--xshift`
  (and the y ones) define the transformation.
- `--min-sigdigits` and the formats control how the new columns are written.
