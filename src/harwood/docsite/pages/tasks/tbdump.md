IRAF's `tbdump`: columns of a photometry table, a line per row. The table is one that
[pconvert](task:pconvert) made, or any FITS or ECSV table.

```console
$ harwood tbdump obj001.fits id,xcenter,ycenter,mag[1] --expr "mag[1] < 18"
```

The columns take IRAF's names, whatever the case, and patterns: `*center`. An element
of an array column is `mag[1]`. The switches for the files of names, formats and data
are IRAF's (`--cdfile`, `--pfile`, `--datafile`). STSDAS `.tab` tables are not read:
convert them to FITS in IRAF with `tcopy`.

[txdump](task:txdump) does it for text catalogues.
