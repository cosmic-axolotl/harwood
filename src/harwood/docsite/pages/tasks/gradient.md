The slope of an image in one of eight directions, in counts a pixel: positive where the image
rises that way, negative where it falls, 0 where it is flat.

```example
title: The slope along the lines
run: harwood gradient red/obj001.fits slope.fits 0
after: reduced
output: |
  -> slope.fits
```

0 is to the right, 90 up, 180 to the left and 270 down; 45, 135, 225 and 315 are the diagonals,
in counts a pixel along x or y times √2. A star comes out as a bright side and a dark one.

It is three pixels on one side less three on the other, the middle ones weighing √2. On a sky
with noise the result has noise too: smooth first, with [gauss](task:gauss), to see faint edges.

What it is good for: the edges of a slit or of a detector's sections, dust rings in a flat, a
background that is not flat. For edges in any direction use [laplace](task:laplace), or two
gradients, 0 and 90, squared and added with [imexpr](task:imexpr).

A gradient is as often negative as positive, and its fractions matter: of an image of integers
make a real one first, with [chpixtype](task:chpixtype). A 1-D image has only 0 and 180. The
pixels are IRAF 2.18's.
