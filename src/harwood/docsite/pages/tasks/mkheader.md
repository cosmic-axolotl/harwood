IRAF's `mkheader`: the keywords of an image, or of a file of FITS cards, added to the header of
others.

```example
title: Give a spectrum the header of a real observation
run:
  - harwood mk1dspec star.fits --nlines 30
  - harwood mkheader star.fits 'mkexamples$objhdr.dat'
output: |
  images: 1
  -> star.fits
```

A file has a card a line, blanks before it allowed: `EXPTIME =                  30. / seconds`. What
is not a card is passed over. The images take the files in order, and the last one serves for
those that are left.

A keyword the image already has keeps its value, and a warning names it. IRAF leaves both in
the header, and reads the first, so the value it uses is the same. To change one use
[hedit](task:hedit). With `--no-append` the new header takes the place of the old, coordinates
included; what says how the pixels are stored stays.
