Takes the sky from the objects, each from the same aperture. An instrument of two apertures sees
the object in one and the sky in the other; then the telescope moves, and they change places. Each
aperture has its own response, so the sky to subtract is the one the *same* aperture saw:

```console
$ harwood bswitch n 1-8 obj
$ harwood bswitch n 1-40 obj 1 --subset 4          # a pair of spectra for each four
$ harwood bswitch n 1-9 obj 1 --no-ids-mode        # as many skies as there are
```

One spectrum is written for each aperture. [addsets](task:addsets) puts the two together, after
[calibrate](task:calibrate) has given each its own sensitivity.

The records need `BEAM-NUM`, the aperture; `OFLAG`, 1 for an object and 0 for a sky; an exposure;
and a linear scale of wavelength, from [dispcor](task:dispcor).

- Each aperture needs a sky for each object, in the order they were taken. If they do not pair up it
  stops: "Spectra are not in quadruples". `--no-ids-mode` takes the mean sky from the mean object
  instead, with any number of each.
- Everything is done in counts per second, and the result is given back the exposure of the objects.
- The extinction is corrected at each spectrum's airmass, unless `EX-FLAG` says it was. Without
  `AIRMASS` it is worked out from `RA`, `DEC` and `HA` or `ST`, for the site in `OBSERVAT` or
  `--observatory`.
- `--weighting` weighs each spectrum by its counts between `--wave1` and `--wave2`, so that one
  taken through cloud counts less.

The count rates go to the file `stats`, added to what is there. One much lower than the others is a
cloud, or a star off the slit:

```
Object statistics for beam 0 -->[obj.0001]
Title: star 4
Obs  Relative CPS   Image            Peak CPS =      1161.
  1        0.70    [n.0001]
  2        1.00    [n.0007]
```

## Against IRAF

The same pixels and the same statistics. What is different:

- With `--no-ids-mode`, if the last spectrum of an aperture was a sky, IRAF gives the difference the
  header and the exposure of that sky. Here it has the last object's.
- An object left without its sky is not in the sum. IRAF leaves its light out and counts its
  exposure, which makes the others fainter.
- Every aperture has its own title in the statistics; IRAF prints the first one's for all.
- `EXPOSURE` and `ITIME`, where they are, change with `EXPTIME`.
- Wavelengths that start under 5 are taken by IRAF for logarithms, whatever the header says. Here
  they are refused, because the extinction table is in Angstroms.
