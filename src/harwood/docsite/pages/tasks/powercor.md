[coincor](task:coincor) as the IIDS needs it, with the power law's exponent as its only choice:

```console
$ harwood powercor n 1-40 nc
$ harwood powercor n 1-40 nc 1 --power 0.98
```

A spectrum whose dead time was corrected already (`CO-FLAG` 0) gets the power law. One with neither
gets both, the dead time being 1.424 ms.

## Against IRAF

The same pixels.
