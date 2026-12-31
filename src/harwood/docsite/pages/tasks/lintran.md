Shift, scale and turn the coordinates in a list, and keep the rest of each line.

```console
$ cat frame1.txt
# x y name
35.7 389.2 A1
100.25 200.125 B2
$ harwood lintran frame1.txt --x1 35.7 --y1 389.2 --x2 36.9 --y2 400
# x y name
36.9  400. A1
101.45 210.925 B2
```

This one takes a list to another image, where the star at (35.7, 389.2) is at (36.9, 400). The
order is always the same: from `--x1 --y1`, multiplied by `--xscale --yscale`, turned by
`--angle` from x towards y, and put at `--x2 --y2`.

To turn a list with its image, give the centre twice:

```console
$ harwood lintran stars.txt --angle 90 --x1 400.5 --y1 400.5 --x2 400.5 --y2 400.5
```

- The coordinates are in columns 1 and 2, or in `--xfield` and `--yfield`.
- A number is written with as many digits as it had, and at least `--min_sigdigits`, which is 3. A list
  of whole pixels, as `412 87`, loses the tenths of a shift: give `--min_sigdigits 6`.
- `INDEF` stays, and with an angle takes the other coordinate with it.
- Lines without numbers there are left as they were, and a warning says which.

If the shift is not known, [geomap](task:geomap) finds it from stars in both images, and
[geoxytran](task:geoxytran) applies it.

## Against IRAF

The same lines, but where IRAF's are not right:

- A number longer than what it had before is `**` in IRAF, or loses digits: `8` moved by 1.2 is `9.`
  there, and `9.2` here. A list that begins with small numbers loses its large ones: `1351` is
  written `1.E3`.
- IRAF's angle is short by one part in 50 million: at 90 degrees, a star at 100000 is out by 0.002.
