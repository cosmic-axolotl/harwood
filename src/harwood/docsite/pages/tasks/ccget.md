Extracts the records of a text catalogue that fall in a field on the sky, as
IRAF's `ccget`: a box of `--lngwidth` by `--latwidth` degrees about `--lngcenter`,
`--latcenter`. The coordinates are converted to `--outsystem`, and the columns
written are chosen with `--exprs` and formatted with `--formats`.

```console
$ harwood ccget catalog.txt field.txt --lngcenter 10:00:30 --latcenter 2:20 --lngwidth 0.2 --latwidth 0.2
```

Column names can be given through `--colaliases` (`c1` for the first
column…), and `--exprs` accepts IRAF's expressions over them. The selection
and every output line are IRAF's.
