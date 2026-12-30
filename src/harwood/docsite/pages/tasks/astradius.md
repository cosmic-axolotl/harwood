IRAF's `astradius`: which of these images are of this place. The coordinates of each header
are precessed to the centre's epoch, and the images within `--radius` arc seconds are listed
with their titles.

```console
$ harwood astradius *.fits 17:17:07 43:08:12 --epcenter 2000 --radius 300
obj019.fits     M92 V
obj020.fits     M92 B
```

The header's `EPOCH` says what year its coordinates are of; without it they are taken as of
the date of the observation. `--ra`, `--dec`, `--epoch`, `--date-obs` and `--ut` name the
keywords when they are others.

The test is a file of [astcalc](task:astcalc) statements, IRAF's `astradius.dat`; `--commands`
takes one of yours, with `clget ("astradius.radius")` and the others in it.
