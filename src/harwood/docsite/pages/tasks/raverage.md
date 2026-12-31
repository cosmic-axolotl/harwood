The mean of a few points at a time along a list: the trend of a cloud of points, and how wide the
cloud is.

```console
$ cat ones.txt
0.0
4.1
1.2
5.3
2.4
$ harwood raverage ones.txt 4
2.5 2.65 2.466441431158124 4
3.5 3.250000000000001 1.811997056656919 4
```

Each line has the mean x, the mean y, the scatter in y and how many points. With one column, x is
the number of the line. With `--nsig 3` two more columns have the mean less and plus three times
the scatter.

To see the trend over the points:

```console
$ harwood graph mags.txt --pointmode
$ harwood raverage mags.txt 100 --sort --nsig 3 > trend.txt
$ harwood fields trend.txt 1,2 | harwood graph --append
```

- `--sort` puts the list in the order of x first. Without it, points that are near in the list
  are averaged, whatever their x.
- There are fewer lines than points: the first one is for the first whole window.
- A long window makes a smooth line, and flattens what is narrower than it.
- The mean follows outliers. For an image there is [runmed](task:runmed), which takes the median.

## Against IRAF

The same digits, but where rounding has spoiled IRAF's sums: a window of one point has scatter 0. IRAF
turns every mean after an `INDEF` into `INDEF`; here the line is left out, with a warning. From a
pipe, IRAF's `sort` does nothing to a list of one column; here it is sorted, as from a file.
