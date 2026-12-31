The mean of a list of numbers, their scatter, and how many there are.

```console
$ cat mags.txt
12.31
12.35
12.28
$ harwood average --input mags.txt
12.313333333333 0.03511884584329 3
$ harwood fields phot.txt 4 | harwood average
```

The first number of each line counts. `INDEF`, blank lines and those with `#` are left out, and a
warning says how many lines began with something else.

The scatter is the standard deviation of one number. The error of the mean is that over the square
root of how many there are.

`average add` puts more numbers in the last sample, and `average sub` takes numbers out, as a
star that turned out to be variable:

```console
$ harwood average add --input more.txt
$ echo 12.28 | harwood average sub
```

One bad value moves the mean and the scatter much. Look at the list with
[phistogram](task:phistogram) first; for images there is [imstatistics](task:imstatistics).

## Against IRAF

The same line. IRAF never ends when the list begins with a word, as with the names of the columns. When
the numbers are large and near each other, as Julian dates, its sums lose the scatter; here they
are exact.
