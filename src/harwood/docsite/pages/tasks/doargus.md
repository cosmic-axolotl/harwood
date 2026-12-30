Takes a night of Argus frames to calibrated spectra without the sky, in one command.

```console
$ harwood doargus obj1.fits,obj2.fits --apref flat.fits --flat flat.fits \
    --arcs1 arc1.fits --fibers 48 --width 6 --crval 5400 --cdelt 2
```

It is [dofibers](task:dofibers) with the defaults of IRAF's argus package, and that page
says what is done and in what order.

## Every other fibre is the sky

Argus, at Cerro Tololo, had two fibres on each arm, one on the object and one on the sky
beside it. So no table is needed: `--skyaps 2x2` is every second fibre from the second.
The sky taken off is the average of all of them. If the first fibre is on the sky, give
`--skyaps 1x2`.

With `--apidtable`, a text file with each fibre's number, beam and title, the titles go to
the spectra. To choose the sky by the beams too, give `--skyaps "" --skybeams 0`.

There are no fibres for the lamp, and so no `--arcaps`. To follow the spectrograph between
arcs, use `--arcs2` or `--skyalign`.

The task serves any instrument with the sky in every second fibre.

## With IRAF

Two reductions IRAF 2.18 made agree, whole, to 1 part in a thousand of the level at the
worst pixel, but for one pixel of one sky, where a value at the limit of the rejection is
kept by one and not by the other. What differs is what [dofibers](task:dofibers) lists.
