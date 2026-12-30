IRAF's `mkechelle`: what an echelle and its crossdisperser put on a detector, or the orders
extracted from it. The blaze, the curved orders and the light each one gets come from the
gratings. For a seed the pixels are IRAF's.

```example
title: A frame of a star with four hundred lines, and scattered light
run: harwood mkechelle ech.fits --nrandom 400 --scattered 25
output: |
  images: 1
  lines: 400
  -> ech.fits
```

A grating is a focal length, grooves a mm, blaze angle, angle of incidence, order, and the
wavelength and dispersion at that order's blaze: `--f --gmm --blaze --theta --order
--wavelength --dispersion`, and the same with a `c` for the crossdisperser. They depend on
each other, so up to two can be left out, with `INDEF`, and are worked out; the wavelength and
dispersion given are corrected to what the rest say. `--listing --no-make` prints what they come
to:

```example
title: What dispersion a grating gives
run: harwood mkechelle x --listing --no-make --dispersion INDEF
output: |
  Echelle grating parameters:
    Focal length = 590. mm
    Grating = 31.6 grooves/mm
    Blaze angle = 63. degrees
    Incidence angle = 69. degrees
    Reference order = 112
    Blaze wavelength of reference order = 5007.49 Angstroms
    Blaze dispersion of reference order = 2.608265 Angstroms/mm
```

With only the order, wavelength and dispersion the dispersion is linear, with a warning, and
extracted orders then have their wavelengths in the header. `--corder 0` is a prism.
`--pixsize` is a pixel in mm; with `INDEF`, focal lengths and dispersions are in pixels.

`--profile` is `gaussian` or `slit`, `--width` wide, or `extracted`, a spectrum a line. A line of
`--lines` is a wavelength, a peak over the continuum and a sigma. An image that exists is only
added to with `--clobber`: that is how a sky goes over a star. `--xc` and `--yc` count from 0, as
IRAF's do.

Two mistakes of IRAF's are not repeated: the scattered light of a crossdisperser takes the
echelle's focal length there, and a prism's dispersion gets smaller with each image of the
list.
