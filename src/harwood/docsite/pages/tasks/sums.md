Adds up everything each aperture saw, the objects apart from the skies: four sums for an instrument
of two apertures.

```console
$ harwood sums n 1-40 total
```

The aperture is `BEAM-NUM` and the kind is `OFLAG`, 1 for an object and 0 for a sky. They are
written in order: the sky of aperture 0, its objects, the sky of aperture 1, its objects. The
title is `Summation:` and that of the first spectrum, and `EXPOSURE` is the exposure of them all.

## Against IRAF

IRAF 2.18's `sums` dies in 64-bit machines ("segmentation violation") before it adds anything. The
sums here were checked against its `addsets`, given the same records.

Reading its source, three more things would be wrong, and are not here: the lines it prints have
the aperture and the kind changed over, the header is that of the last spectrum of the aperture,
even if that is a sky and the sum is of objects, and integer spectra give an integer sum.
