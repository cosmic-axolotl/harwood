The magnitude of the light inside polygons: [phot](task:phot) with an outline of
your own in place of the circle, for what is not round.

```console
$ harwood polymark ngc660.fits ngc660.ver ngc660.coo
$ harwood polyphot ngc660.fits ngc660.ver --annulus 60 --dannulus 15 --zmag 25 --epadu 2
```

`--polygons` is [polymark](task:polymark)'s file: a vertex a line, `x y`, and a
semicolon after each polygon. Left alone, each is measured where it was drawn;
with `--coords`, at every place listed for it, so that one outline can measure
the same region of many objects.

The outline is moved to the centre found around its own (`--calgorithm`,
[center](task:center)'s): on a galaxy, or anything with no peak in the middle,
`--calgorithm none` leaves it where it is. The sky is that of an annulus around
the centre, [fitsky](task:fitsky)'s, and **the annulus has to begin outside the
polygon**: `minrad` in the table is how far the polygon reaches, and the run says
when the sky is being measured over the object. In a crowded place, measure the
sky apart and give it with `--salgorithm constant --skyvalue`.

The light is summed line by line of the image, with the fraction of each pixel
at the two ends. The table has phot's columns with one aperture, and with an
image that carries its variance and flags, phot's `merr` from the variance and
`pdq`. `pid` says which polygon it was and `nver` how many vertices. `pier` is
IRAF's code: 802 for a polygon that goes off the image, 803 outside it, 805 with
bad pixels.

## Next to IRAF

`--format iraf` writes IRAF's `.ply`, and the files are the same but for three
things, all IRAF's:

- IRAF moves the same polygon from place to place and carries the rounding of
  each move to the next. Along the 123 stars of a Skinakas frame the area ends
  a few hundredths of a pixel off, and the flux up to two parts in ten
  thousand. harwood moves the polygon that was drawn; made to carry the
  rounding, it writes IRAF's file to the last digit.
- The error IRAF writes for a polygon with less light than its sky is whatever
  was in memory; here it is undefined, like the magnitude.
- With `--no-emission`, IRAF divides the noise by all the counts in the polygon
  instead of by what is missing from the sky, and the error comes out many times
  too small.

## With the cursor

`--interactive` or `--icommands`: `g` draws a polygon there and then, space
measures it at the cursor and writes, `j` where it stands, `n` and `l` measure the
next of the list and all the rest, and `t`, `s`, `a`, `p`, `o` are
[phot](task:phot)'s. In IRAF `:m 3` and `:n 3` are changed about, and `:n` moves
without measuring; here they do what the manual says.
