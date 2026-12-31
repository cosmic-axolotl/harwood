Divides each spectrum by the flat of its aperture, the ones [flatfit](task:flatfit) makes:

```console
$ harwood flatdiv n 1201-1220 nf flat 1201
$ harwood flatdiv n 1201-1220 n flat 1201          # written over the spectra themselves
```

The counts missed are corrected first, as [coincor](task:coincor) does, unless they were already or
`--no-coincor` is given. That correction is for the IIDS: for any other detector give
`--no-coincor`, or its own `--ccmode` and `--deadtime`.

`QD-FLAG` 0 in the header says a spectrum was divided, and then it is skipped. A skipped one, or one
that is not there, keeps its number, so that the new names still go with the old. Where the flat is
zero the spectrum is left as it is.

## Against IRAF

The same pixels with `--no-coincor`, and with spectra that have `CO-FLAG`.

Without `CO-FLAG`, which is how spectra come, IRAF 2.18 corrects only the power law and leaves out
the dead time, though it says in the header that both were done. The two differ by 1 per cent at
17 counts a second, and by more at higher rates. Here both are done: `flatdiv` gives what
`coincor` and then `flatdiv --no-coincor` give, in IRAF too.
