Finds the lines identified in one spectrum with [rvidlines](task:rvidlines)
again in other spectra, and fits a redshift to each, as IRAF's `rvreidlines`.
Each reference line is moved by `--shift` (in the spectrum's units), centred
on the new spectrum within `--cradius` pixels, and the velocity is the
weighted mean redshift of the lines that have a rest wavelength.

```console
$ harwood rvreidlines galaxy.fits galaxy2.fits galaxy3.fits --shift INDEF --verbose
```

With `--shift INDEF` the shift is found: the commonest difference between the
reference lines and the new spectrum's peaks. That works for a large shift
but can lock onto the wrong lines, so check the velocity it gives. With
`--addfeatures` lines from `--coordlist` are added at the redshift found.

A multispec or long-slit reference is first carried to its own other
apertures or lines (`--step`, `--trace` to go line by line from the last),
then to each image. Records already in the database are kept unless
`--override`. Each spectrum gets a record in the database and, in the log, its
lines and velocities as rvidlines writes them.

It runs in batch, as IRAF's does with `interactive=no`. IRAF's interactive
review of each spectrum is not there; open the spectrum in rvidlines for that.
Everything it prints, logs and records is IRAF's. That includes two of its
habits: the labels stay in place when a lost line is dropped, so a line after
it takes its neighbour's name, and `--nlost` never stops a trace.
