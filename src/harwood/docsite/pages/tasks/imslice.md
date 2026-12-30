Cuts an image into images with one axis less: a cube into its planes, an image into its lines.
[imstack](task:imstack) is the way back.

```example
title: A cube made of three frames, and cut again
run:
  - harwood imstack red/obj001.fits,red/obj002.fits,red/obj003.fits cube.fits
  - harwood imslice cube.fits plane 3
after: reduced
output: |
  Copied image cube.fits [1:100,1:100,2] -> plane002 [1:100,1:100]
```

The last argument is the axis that is cut. For a cube with a spectrum along its third axis:

| axis | each slice is | how many |
|---|---|---|
| 3 | an image at one wavelength | one for each wavelength |
| 2 | a long-slit spectrum along x | one for each line |
| 1 | a long-slit spectrum along y | one for each column |

The names are the output's with 001, 002 and so on. There is one file for each pixel of the
axis, so a cube with 4000 wavelengths makes 4000 files; a section cuts only a part:

```console
$ harwood imslice "cube.fits[*,*,100:120]" plane 3
```

and for one plane [imcopy](task:imcopy) is enough: `harwood imcopy "cube.fits[*,*,100]"
plane.fits`.

## The coordinates

A slice keeps the world coordinates of the whole cube: `WCSDIM` is still 3, and `WAXMAP01`
says which of the axes the image has and where the other was cut. So a plane still knows its
wavelength, for the tasks that read these cards, IRAF's and harwood's
[wcsctran](task:wcsctran) among them.

An image that has one axis, or fewer than the one asked for, is left out with a warning, and
the others are done.

Pixels, names and the cards of the world system are IRAF 2.18's, for images of two, three and
four axes cut along each.
