Combines flats read out by several amplifiers, one for each filter: `Flat` becomes `FlatB.fits`,
`FlatV.fits` and so on. It is [flatcombine](task:flatcombine), and `--process` runs
[quadproc](task:quadproc).

```console
$ harwood quadproc 'flat*.fits' --output flats --overscan --trim --zerocor --zero Zero.fits
$ harwood qflatcombine 'flats/*.fits' Flat
$ harwood quadproc obj.fits --output obj_red.fits --overscan --trim --zerocor \
    --zero Zero.fits --flatcor --flat FlatV.fits
```

Take the bias out before. The flats are scaled to a common level, and scaling the bias with the
light leaves an error that is different for each amplifier.

The mode that scales each flat is that of the whole image. With gains far apart it is the mode of
one of the amplifiers, which is as good, as the lamp is the same for all. `--statsec` chooses the
place.

## Against IRAF

The same pixels, header and log for processed flats. IRAF combines raw integer images in integers:
each pixel, once scaled, loses its fraction, and the flat comes out about half an ADU low. Here it
does not.

IRAF processes the flats themselves unless told not to; here that is asked for, with `--process`.
