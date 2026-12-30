Paint regions on a mask: circles, boxes, polygons, columns. Each line of a text file is one.

```console
$ cat bad.reg
circle 30 30 8
box 1 1 64 3
$ harwood mskregions bad.reg bad.pl red/obj001.fits
Creating mask bad.pl using reference image red/obj001.fits
    Using regions file bad.reg
```

The third name is an image, for the size of the mask. Without it, give `--dims 100,100`.

| | |
|---|---|
| `point x y` | a pixel |
| `circle x y r` | |
| `ellipse x y r ratio theta` | `ratio` is the short axis over the long one |
| `box x1 y1 x2 y2` | two corners |
| `rectangle x y r ratio theta` | centre, half the length, and an angle |
| `polygon x1 y1 x2 y2 x3 y3 ...` | |
| `vector x1 y1 x2 y2 width` | a line with a width |
| `pie x y t1 t2` | between two angles |
| `columns 3-5,10`, `lines 7` | whole columns and lines |
| `cannulus`, `eannulus`, `rannulus`, `pannulus` | rings: a circle's, an ellipse's, a rectangle's, a polygon's |

Angles are in degrees, from the x axis, anticlockwise. A line can be an expression too, where `p`
is the mask so far: `(p == 0) && box (15, 15, 40, 25)`.

Regions are painted in order, with `--regval`, or with 1, 2, 3 for `--regnumber number`, and the
last one wins. `--append` paints on a mask that exists. To make a mask of one expression there is
[mskexpr](task:mskexpr), and to fix the pixels, [fixpix](task:fixpix).

## Against IRAF

The same masks, but for a circle past the edge of the image, where IRAF marks the edge, and for
`columns`, which in IRAF marks what was in memory. IRAF was compared with its source mended there.
A line that is not a region is told, and the others are painted; an expression with a wrong name
stops IRAF.
