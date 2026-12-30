Columns of a text file, in the order you ask for.

```console
$ cat stars.txt
# name  mag  color
A 12.1 0.3
B 13.4 0.8
"C 2" 11.0 1.1
$ harwood fields stars.txt 3,1
0.3   A
0.8   B
1.1   C 2
```

Words are apart by blanks, and one in quotes is whole. Lines that begin with `#` are left out.
`4-2` gives the columns backwards. `--lines 1-10,15` takes only those lines, counting the ones with
`#` too.

A line with fewer columns gives what it has, and a note says how many there were;
`--quit-if-missing` stops there instead. `STDIN` as the file reads a pipe.

For a table of [phot](task:phot) use [txdump](task:txdump), which knows the columns by name.

## Against IRAF

The same text.
