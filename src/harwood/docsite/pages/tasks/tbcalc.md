IRAF's `tbcalc`: a column of a table from an expression on the others. A name that is
not there is a new column.

```console
$ harwood tbcalc obj001.fits snr "1.0857 / merr[1]"
```

Angles are in radians, as in IRAF's, and `rownum` is the row's number.
