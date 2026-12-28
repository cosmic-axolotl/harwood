IRAF's `tbsort`: a table in the order of one column, or of several, the first one
first.

```console
$ harwood tbsort obj001.fits mag[1]
$ harwood tbsort obj001.fits group,mag --output sorted.fits
```

IRAF writes over its input; here only when `--output` names it.
