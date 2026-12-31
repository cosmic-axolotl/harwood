Puts back the counts the detector missed. While it deals with one photon it does not see the next,
so the brighter the light, the more are missing:

```console
$ harwood coincor n 1-40 nc
$ harwood coincor n 1-40 --inplace                    # corrected where they are
$ harwood coincor phot 1-10 pc 1 --ccmode photo --deadtime 5e-8
```

`--ccmode iids` is the scanner's: with *c* the counts, *t* the exposure and *d* the dead time,

    -t ln(1 - c d / t) / d

and then the power law `t (c/t)^power`, which Massey and De Veny found was still needed.
`--power 1` leaves it out. `--ccmode photo` is a photometer's, `c exp(c d / t)`.

Do it before anything that changes the counts. `CO-FLAG` in the header says what was done: 0 the
dead time, 1 the power law too, 2 the photometer's. A spectrum with 1 or 2 is skipped; one with 0
goes on from the power law.

Pixels with more counts than the dead time lets through are saturated. They are left without that
part of the correction, and counted in a warning.

## Against IRAF

The same pixels. With no output IRAF writes over the spectra; here that has to be asked for, with
`--inplace`. An exposure of zero gives an empty spectrum in IRAF; here the counts are copied, and
the run says they were not corrected.

IRAF's package lists a third mode, `power`, that its task refuses. The power law alone is what a
spectrum with `CO-FLAG` 0 gets.
