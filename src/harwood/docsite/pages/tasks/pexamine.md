IRAF's `pexamine`: a photometry catalogue on a plot -- one column against another, or a
histogram -- with the image beside it. A key on a star shows its values, its radial
profile, its surface or its contours, and marks it for deletion. What is left is
written as a new catalogue.

```console
$ harwood pexamine obj001.mag --image red/obj001.fits
$ harwood pexamine obj001.als good.als --image red/obj001.fits --deletions bad.als
```

The first plot is the error against the magnitude. The good stars make a narrow band
that rises to the faint end; a star above it was measured badly. Go to one, press `r`
to see what is there, and `d` if it should go.

| | |
|---|---|
| `x`, `h` | a column against another; a histogram |
| `o` | the values of the star nearest the cursor |
| `r`, `s`, `c` | its radial profile, surface, contours |
| `m` | the pixels around it |
| `l` | the columns the catalogue has |
| `d`, `u` | mark for deletion; unmark |
| `(`, `)`, `v`, `^` | mark every star to the left, to the right, below, above |
| `b` | mark the stars in a box: one corner, and `b` again at the other |
| `t` | the five keys above mark, or unmark |
| `f` | delete what is marked |
| `z` | bring every star back |
| `p` | draw again, with the limits just set |
| `e` | end, and write the catalogues |
| `q` `q` | end, and write nothing |

Over the plot a key acts on the star nearest on the plot; over the image, on the star
within `--match-radius` pixels. IRAF has one cursor at a time, changed with `g` and `i`;
in the window it is where the mouse is.

`d` only marks. A star marked and not deleted with `f` stays in the catalogue, as in
IRAF, and harwood says so at the end.

## Colon commands

`:xcolumn chi` and `:ycolumn`, `:hcolumn` choose what is plotted, from the columns read:
`ID`, the position, the sky, `MAG` and `MERR`, and for daophot `CHI`, `SHARPNESS`...
`:usercolumns sum,flux` reads more. The parameters of each plot are set by name --
`:x1 15`, `:nbins 20`, `:router 12` -- and `:eparam histplot` lists them. The same can be
given in the command line:

```console
$ harwood pexamine obj001.als --xcolumn mag --ycolumn chi --set xyplot.y1=0,xyplot.y2=5
```

## Without the window

`--gcommands` and `--icommands` read the cursors from files, with lines `x y 1 key`, as
IRAF does. After a session in the window the two files are written beside the output, so
it can be done again.

```console
$ cat faint.cur
20 0 1 )
0 0 1 f
0 0 1 e
$ harwood pexamine obj001.mag good.mag --gcommands faint.cur --deletions faint.mag
```

This deletes every star fainter than 20 and writes the last plot, as SVG, in the run's
directory; `--graphs name` writes all of them.

## Where it is not IRAF's

IRAF, with `first_star` above 1, deletes other stars than the marked ones, and leaves
out of the output those it did not read. With a FITS table it takes undefined values for
positions, and a key can go to a star that has none. Neither happens here. The rest --
the text, the catalogues and each mark of the plots -- is held to IRAF's by 39 sessions.
