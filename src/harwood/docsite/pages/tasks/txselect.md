IRAF's `txselect`: a new text catalogue with the stars an expression is true for, the
header and every field as they were.

```example
title: Only the stars measured to better than 0.05 mag
after: found
run:
  - harwood phot red/obj001.fits obj001.coo obj001.mag --apertures 4,6 --annulus 10 --dannulus 5 --epadu 2 --zmag 25 --exposure EXPTIME --format iraf
  - harwood txselect obj001.mag good.mag "merr[1] < 0.05"
```

The expression has the fields' names, numbers, `INDEF`, IRAF's operators (`&&`, `||`,
`!`, `?=` for a pattern) and its functions, with angles in degrees. With several
catalogues, give as many output names, or a directory.
