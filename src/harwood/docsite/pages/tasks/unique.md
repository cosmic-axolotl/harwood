Drop each line that is equal to the one before it.

```console
$ sort names.txt | harwood unique
m31
m92
ngc660
```

Only neighbours are compared, so the list has to be sorted for all the repeated lines to go. Two lines
are equal when every character is, blanks included.

With several files, each one has its name above. To count the repeated lines there is the shell's
`uniq -c`.

## Against IRAF

The same lines. When the last line of the file has no newline, IRAF takes it as different from the
same line before it.
