Fit a surface to points x, y, z: how a focus, a zero point or a background changes over a field.

```console
$ harwood surfit seeing.txt
$ harwood surfit seeing.txt --xorder 3 --yorder 3 --xterms half --image seeing_map
$ harwood surfit seeing.txt --coordinates stars.txt
```

The points can be anywhere. The answer has the coefficients with their errors, a table with the
surface and the residual at each point, and the reduced chi square.

- `--xorder` and `--yorder` count terms: 2 and 2 is a plane with an xy term, and 3 and 3 is a
  quadratic. `--xterms half` leaves out the highest cross terms, and `none` leaves out all.
- `--image` writes the surface as an image of `--ncols` by `--nlines`, with x and y in its header.
- `--coordinates` gives the surface at other places. Give `--fit` to add them to a file.
- Outside the points the surface means nothing, so places there are left out. `--xmin`, `--xmax`,
  `--ymin` and `--ymax` make the limits wider.
- With `legendre` or `chebyshev` the curve is the same as with `polynomial`, but the terms depend
  less on one another. Their x and y go from -1 to 1 between the limits.
- `--weighting instrumental` takes the fourth column as the error of z. `user` takes it as the
  weight itself, and is the default: for a list whose fourth column is something else, as
  [daofind](task:daofind)'s sharpness, give `--weighting uniform`.

For the surface of an image there is [imsurfit](task:imsurfit).

## Against IRAF

The same digits, but with `--weighting instrumental`: IRAF's help says that the fourth column is the
error, and its program uses 1 / z**2 instead. With weights and a very small z, as a flux, IRAF's
errors of the coefficients depend on the unit; here they do not.
