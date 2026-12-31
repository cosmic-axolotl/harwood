Writes the section of an image that each amplifier read, one for each line. They are ready to be
given to other tasks:

```console
$ harwood quadsections obj.fits
obj.fits[3:34,1:30]
obj.fits[47:78,1:30]
obj.fits[3:34,31:60]
obj.fits[47:78,31:60]
$ harwood quadsections obj.fits --window biassec > bias.lis
$ harwood imstatistics @bias.lis
```

`--window` says which part of each amplifier's:

- `datasec`: the pixels with light.
- `trimsec`: what is left of them after the trim.
- `biassec`: the overscan. An image already trimmed has none.
- `reflect`: `--section`, given in the first amplifier's part, and the same place in the others,
  turned about as they read. The same distance from each amplifier's corner.
- `duplicate`: the same, without turning.

With the first three `--section` keeps only what is inside it. A section in the name of the image
does the same, for that image.

`--template` is the line to write: `$I` is the image, `$S` the section, `$A` the amplifier, `\n` a
new line and `%20t` goes to column 20.

```console
$ harwood quadsections obj.fits --window trimsec --template 'amp $A%10t$S\n'
```

## Against IRAF

The same sections, except where IRAF's are off:

- `reflect` and `duplicate` in a header with sections for each amplifier: IRAF counts the place from
  column 0 of the image and not from the first column of data, so that everything is displaced by
  the columns and lines that come before them, and some of the data are left out. The same in
  [gainmeasure](task:gainmeasure), [qstatistics](task:qstatistics) and
  [qhistogram](task:qhistogram).
- In a list, IRAF gives `datasec` for every image that comes after a trimmed one.
- The trim of an older header with one amplifier: see [quadsplit](task:quadsplit).
