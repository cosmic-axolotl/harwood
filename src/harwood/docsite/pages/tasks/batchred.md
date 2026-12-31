Writes the commands that reduce a night of IIDS or IRS spectra: [standard](task:standard),
[sensfunc](task:sensfunc), [bswitch](task:bswitch), [calibrate](task:calibrate) and
[addsets](task:addsets).

```console
$ harwood batchred n ngc '21-28;31-38' --stars 'hz44=1-4;feige34=9-12'
$ harwood process
```

The quotes are for the shell, where `;` would end the command. Each group is one run of
bswitch, that is, one object.

The spectra have to be in wavelength already. The new ones are `bngc` with the sky subtracted,
`cngc` in flux and `angc` with the two apertures averaged, numbered from `--start-rec`.

Nothing is run. The file, `process.sh`, has one command a line, to be read and changed:

```
#---STANDARD---
harwood standard n.0001.fits,n.0002.fits,n.0003.fits,n.0004.fits std --star-name hz44 ...
#---SENSFUNC---
harwood sensfunc std --sensitivity sens --function chebyshev --order 7 ...
#---BSWITCH---
harwood bswitch n 21-28 bngc 1 --stats stats ...
```

[process](task:process) runs it, and so does a shell. `--proceed` runs it at once. `--append` adds
another night to the file. Any of the steps can be left out: `--no-standard --no-sensfunc` when the
sensitivity is known.

Look at the sensitivity before believing the fluxes: run that line by hand with `--interactive`.

## Against IRAF

IRAF asks for all this a question at a time. The commands are the same, with harwood's names for the
parameters. The numbers of the new spectra are worked out from the headers when the file is written,
so the records have to be there.

The fluxes differ from IRAF's in the fifth figure, because its file of standards keeps five figures
and harwood's keeps all of them. With `--format iraf` in the line of `standard` they are the same.
