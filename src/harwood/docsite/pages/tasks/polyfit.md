Fit a polynomial to a list of points.

```console
$ cat focus.txt
1 3.1
2 4.9
3 7.2
4 8.8
5 11.1
$ harwood polyfit focus.txt 1
        1.05          1.99
   0.1980738    0.05972151
```

The first line has the coefficients, from the constant up: y = 1.05 + 1.99 x. The second has the
error of each. The 1 is the order, the highest power of x.

To see the curve over the points:

```console
$ harwood graph focus.txt --pointmode
$ harwood polyfit focus.txt 1 --listdata | harwood fields STDIN 1,2 | harwood graph --append
```

- `--verbose` adds the reduced chi square, how good the correlation is, the scatter of the
  residuals and a table with the curve at each point.
- With `--weighting instrumental` the third column has the error of each y. The chi square is then
  near 1 if the curve and the errors are right.
- `--weighting statistical` is for counts, whose error is their square root.
- A high order follows the noise. Go up only while the scatter of the residuals goes down
  clearly.
- No point is rejected. [curfit](task:curfit) has a window for that, and other functions.

## Against IRAF

The same digits when IRAF's fit is good. It works in single precision, which is not enough for a
high order or for x far from zero: near x = 5000, its cubic misses the points by thousands. It also
gives zeros for a list where y is constant. There the fit is done in double precision, and a note
says so. IRAF reads only the first 1000 points, and here all are used.
