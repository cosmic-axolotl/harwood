Each column of a text file in a file of its own, for the tasks that take one list for each thing.

```console
$ harwood columns phot.txt 3
  -> col.1
  -> col.2
  -> col.3
$ harwood columns phot.txt 3 --outroot m92.
```

Without a number, there are as many files as the first line has columns. Words in quotes are one
column. Lines that begin with `#` and blank ones are left out.

A line with fewer columns leaves a blank line in the files, so that line 10 of each is still the
same star. A warning says how many there were.

It does not write over files that exist. [fields](task:fields) prints some of the columns, in any order, and
[joinlines](task:joinlines) puts files side by side again.

## Against IRAF

The same files. IRAF takes a comment that has blanks before it as data.
