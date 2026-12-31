An image along a line at any angle: across the arm of a galaxy, along its major axis, or
through two stars.

```example
title: From one side of a star to the other
run: harwood pvector red/obj001.fits 72 38 77 38 --vec_output STDOUT
after: reduced
output: |
  1.0  2271.7170
  2.0  7844.5908
  3.0  15865.1729
  4.0  17497.2344
  5.0  10778.5459
  6.0  3581.9729
```

The numbers are the ones along the line, one pixel apart, and the values. Without `--vec_output`
they are a graph.

```console
$ harwood pvector m51.fits 210 340 480 395 --width 5
$ harwood pvector m51.fits --theta 35 --xc 345 --yc 367 --length 200
$ harwood pvector m51.fits 210 340 480 395 --vec_output arm.fits --out_type image
```

- The line is given by its two ends, or by `--theta`, in degrees from x towards y. `--xc` and `--yc`
  are then its centre, or the image's when they are not given, and without `--length` it goes to
  the edges.
- `--width` takes the mean of as many pixels across the line. The noise goes down, and what is
  not straight is blurred.
- Between the pixels the value is worked out from the four around it, so the noise of a slanted
  line is a little less than that of a row.
- A wide line may go past the edge. What there is there is said by `--boundary`: `constant` (with
  `--constant`), `nearest`, `reflect`, `wrap` or `project`.
- `--vec_output` with text adds to a file that exists. An image has to be new; its header is the
  first one's without the coordinates, and the line is in the card VSLICE.

[prow](task:prow) and [pcol](task:pcol) are faster for a line along an axis, and
[ringavg](task:ringavg) is better for a round object.

## Against IRAF

The points, the text and the graph are IRAF's, with every width and boundary but `project`, at which
IRAF stops with an error. IRAF writes the ends in the card VSLICE as x1,x2 to y1,y2; here
it is x1,y1 to x2,y2, as in the title of the graph.
