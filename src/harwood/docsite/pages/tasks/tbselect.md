IRAF's `tbselect`: a new table with the rows an expression is true for.

```console
$ harwood tbselect obj001.fits good.fits "merr[1] < 0.05 && mag[1] < 20"
```

The functions take angles in radians here, and in degrees in
[txselect](task:txselect): that is how IRAF's two are. A comparison with `INDEF` is
the way to find what was not measured.
