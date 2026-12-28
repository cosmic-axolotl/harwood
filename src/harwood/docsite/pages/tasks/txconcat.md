IRAF's `txconcat`: text catalogues one after the other, in one file. They have to be of
the same task, since the columns of the first describe all of them.

```console
$ harwood txconcat field1.mag,field2.mag both.mag
```

The numbers are not changed: [txrenumber](task:txrenumber) makes them unique. For
catalogues of different daophot tasks there is [pfmerge](task:pfmerge).
