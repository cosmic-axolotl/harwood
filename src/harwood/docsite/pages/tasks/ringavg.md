The mean of the pixels in rings about a centre: the profile of a star or of a galaxy, as numbers.

```example
title: The profile of a star
run: harwood ringavg red/obj001.fits 74.67 38.27 --r2 6
after: reduced
output: |
  #  R min    R max     Npix    Average    Std Dev    Std Err
      0.00     1.00        4  1.561e+04       1576      788.2
      1.00     2.00        9       8489       1780      593.5
```

A pixel is in the ring its centre is in. `--r1` and `--r2` are where the rings begin and end, and
`--dr` how wide each is. The last column is the error of the mean, the scatter over the square
root of how many pixels there are. A ring with a companion in it shows: its scatter jumps.

The centre has to be good, as an error of half a pixel flattens the first rings. Take it from
[imcntr](task:imcntr). For a galaxy, that is not round, use [ellipse](https://photutils.readthedocs.io/en/stable/user_guide/isophote.html).

## Against IRAF

IRAF makes a list of radii first, with two decimals, and sorts it into rings. A pixel at 2.004 is
then in the ring that ends at 2. Here the radii are not rounded, and now and then a pixel is in
the next ring. With the radii rounded the text is the same.
