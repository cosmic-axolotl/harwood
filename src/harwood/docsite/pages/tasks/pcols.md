The mean of some columns of an image, as a graph. In a long slit spectrum it is the way to see a
faint object: its trace may be under the noise in each column and stand out in the mean of a
hundred.

```console
$ harwood pcols slit.fits 800 900
$ harwood pcols bias001.fits 1050 1070
```

The second one is the overscan, line by line: if it bends, [colbias](task:colbias) should fit it with
more than a constant.

The two columns count, and their order does not matter. If the trace is tilted, the mean of many
columns makes the object wider than it is.

The other parameters are those of [prow](task:prow).

## Against IRAF

The same graph, point by point.
