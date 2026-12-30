Draws polygons on an image, for [polyphot](task:polyphot) to measure: a galaxy,
a jet, the part of a star that a neighbour does not reach.

```console
$ harwood polymark ngc660.fits ngc660.ver ngc660.coo
```

In the window, `g` begins a polygon, space marks each vertex, and `q` closes it.
Then space, wherever that outline is to be measured, writes the place: once over
the object itself, or over as many as share the outline.

| key | |
|---|---|
| `g` | draw a polygon: space at each vertex, `q` to close it |
| space | write the polygon, and the cursor as a centre for it |
| `f` | show it at the cursor, writing nothing |
| `m` / `l` | show the next polygon of the file / all the rest |
| `r` | back to the start of the file |
| `:m 3` | show number 3 |
| `q` | done |

A polygon goes to the file at the first space after it is closed: one drawn and
left is not kept, as in IRAF.

The two files are IRAF's, plain text counted from 1. The polygons have a vertex
a line and a semicolon after each polygon; the coordinates have the centres of
the first polygon, a semicolon, those of the second, and so on. Files that exist
are kept, and what is drawn goes after what is there. `--icommands file` takes
the keys from a file, which is how they were checked against IRAF's.
