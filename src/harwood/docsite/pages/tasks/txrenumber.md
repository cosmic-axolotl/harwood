IRAF's `txrenumber`: the stars of a text catalogue numbered 1, 2, 3... in the order they
are in. After [txsort](task:txsort) the brightest is number 1; after
[txconcat](task:txconcat) no number is there twice.

```console
$ harwood txrenumber sorted.mag
$ harwood txrenumber field2.mag --idoffset 1000
```

`--idoffset 1000` starts at 1001, and `--id` names another field than `ID`. IRAF writes
over its input; here only when `--output` names it.
