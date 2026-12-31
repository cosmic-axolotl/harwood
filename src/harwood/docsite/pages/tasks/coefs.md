Takes the dispersion that the reduction at the telescope left in the header of an IIDS or IRS
spectrum to the database, as if [identify](task:identify) had found it:

```console
$ harwood coefs arc 1-4
$ harwood refspectra 'n.*.fits' --references arc.0001,arc.0003
```

`DF-FLAG` is the number of terms and `DF1`, `DF2` and on are a Legendre series over pixels 1 to
1024. The solution goes to `database/idarc.0001`, and there are no lines in it to look at again.

## Against IRAF

The same record, term by term, with four decimals. Done twice, it takes the place of the first; IRAF
adds another below it and reads the last.

With these records, [dispcor](task:dispcor) gives what IRAF's does.
