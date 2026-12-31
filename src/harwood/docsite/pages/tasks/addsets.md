Adds spectra a few at a time: the first two, the next two, and so on. For spectra kept one to a
file, named by a root and a record number, as the IIDS and the IRS wrote them (`n.0001.fits`,
`n.0002.fits`...):

```console
$ harwood addsets n 1-100 sum                # 50 new ones, sum.0001 to sum.0050
$ harwood addsets n 2001-2023 sum 1 --subset 4
```

The usual pair is the two apertures of the instrument, after [bswitch](task:bswitch): both saw the
same object, one after the other.

Counts are added. Spectra in flux (`CA-FLAG` 0) are averaged, the longer exposures weighing more;
`--no-weighting` weighs them alike. `EXPOSURE` becomes the exposure of them all, and the rest of
the header is the last one's.

The spectra are put together pixel by pixel. If their wavelengths are not the same the run says so:
put them on one grid with [dispcor](task:dispcor), or use [scombine](task:scombine).

A last group with too few records is written anyway, and said.

## Against IRAF

The same pixels. IRAF dies on that last group, reading an image it has already closed. It also
corrects only `EXPOSURE`: here `ITIME` and `EXPTIME`, where the header has them, change with it,
because other tasks read them first. Spectra in flux and in counts are not mixed.
