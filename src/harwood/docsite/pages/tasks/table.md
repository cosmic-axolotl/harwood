A list of names in columns side by side, to read or to print.

```console
$ harwood table names.txt --ncols 3
      ngc660                  m31                     ngc1068
      m92                     m33                     vega
      m51                     ic10
$ harwood hselect "*.fits" OBJECT yes | sort | harwood unique | harwood table
```

The names go down each column, and then to the next. There are as many columns as fit, or
`--ncols` at most. `--first_col` and `--last_col` say where on the line the table is, and
`--maxstrlen` cuts the names.

It does not sort: put `sort` before it. With several files, each one is a table with its name
above.

## Against IRAF

The same tables. When a name is longer than the table it is cut, as in IRAF, but here a warning says
so.
