IRAF's `tbconcat`: photometry tables of the same task one after the other.

```console
$ harwood tbconcat field1.fits,field2.fits both.fits
```

The parameter `TASK` in the headers says which task made each; `--task` names another.
