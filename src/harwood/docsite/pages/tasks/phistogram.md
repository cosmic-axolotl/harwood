How many pixels have each value: where the sky is, whether the detector saturates, whether an
image was scaled.

```example
title: The first bins of a reduced frame
run: harwood phistogram red/obj001.fits --nbins 5 --z1 0 --z2 500 --listout
after: reduced
output: |
  50. 0
  150. 0
  250. 7313
  350. 1866
  450. 178
```

`--listout` lists the middle of each bin and its count. Without it, there is a graph:

```console
$ harwood phistogram obj001.fits
$ harwood phistogram obj001.fits --z1 200 --z2 400 --nbins 50 --plot_type box --no-logy
$ harwood phistogram magnitudes.txt --binwidth 0.5 --no-logy
$ harwood phistogram obj002.fits --append --pattern dashed
```

- A text file is a list, with a number at the beginning of each line. `STDIN` or `-` reads it from the
  standard input.
- The bins are `--nbins` in number, or `--binwidth` wide. In an image of integers `--autoscale`
  changes how many they are, so that all have as many whole numbers in them.
- What is equal to `--z2` is left out, unless `--top_closed` is given. With few values, as the
  magnitudes of some stars, this is the brightest or the faintest one.
- `--hist_type cumulative` adds up as it goes, and `difference` and `second_difference` take each
  bin from the next one.
- The y axis is logarithmic, and accepts zero: under 10 it is linear.

An image of integers with empty bins at regular steps was multiplied by something, or has
fewer bits than it says. [bitcount](task:bitcount) looks at that.

## Against IRAF

The bins, the lists and every point of the graphs are IRAF's. When differences go under zero and
`--wy1` leaves them out, a warning says so.

[imhistogram](task:imhistogram) is the other one IRAF has: it reads only images.
