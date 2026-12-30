Values between the points of a table: an extinction curve, a filter, a calibration.

```console
$ cat curve.txt
4000 1.2
5000 2.5
6000 3.1
7000 2.2
$ cat at.txt
4500
6500
$ harwood interp curve.txt --input at.txt
       4500.        1.9177
       6500.        2.8167
$ harwood interp curve.txt --x1 4000 --x2 7000 --dx 1000 --int-mode linear
       4000.           1.2
       5000.           2.5
       6000.           3.1
       7000.           2.2
```

`--x1`, `--x2` and `--dx` make a curve, and no file of points is needed. The x's of the table have
to go one way, up or down.

`spline` is a curve through the points: two parabolas, one by the points on each side, blended. It is
smooth, and does not swing between points as a cubic spline can. `linear` is straight lines, for
a table that is dense or has steps.

Past the ends of the table both only guess, and a warning says how many points were there.

## Against IRAF

The same numbers. IRAF's curve is a spline even with `linear`, loses its last point when `--dx` is
not exact in binary, as 0.1, and gives nothing when it goes down. A blank line among the points
gives the last value once more in IRAF; here it is skipped.
