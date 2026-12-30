The curvature of an image: the pixels around each one less the pixel itself. It is 0 on a flat
sky and on a steady slope, and far from 0 at points, lines and edges.

```example
title: Points and edges
run: harwood laplace red/obj001.fits edges.fits
after: reduced
output: |
  -> edges.fits
```

The centre of a star is **negative**, -17939 counts in the brightest of that frame, with a
positive ring around it. An edge is a positive line beside a negative one.

| `--laplace` | the neighbours |
|---|---|
| `xycentral` | the four at the sides |
| `diagonals` | the four at the corners, less by √2 |
| `xyall` | the lines and columns of the 3 x 3 box, averaged |
| `xydiagonals` | the sides and the corners, averaged |

Cosmic rays are sharper than stars, and stand out in it:
[cosmicrays](task:cosmicrays) with `--algorithm lacosmic` is built on this.

In a 1-D image the sign is the opposite, positive at a peak, as in IRAF.

The noise of the image is multiplied by about 4.5 with `xycentral`; smooth first, with
[gauss](task:gauss), for what is faint. Of an image of integers make a real one first, with
[chpixtype](task:chpixtype). The pixels are IRAF 2.18's.
