IRAF's `galactic`: a list of coordinates from equatorial to galactic, or back with
`--in-coords galactic`. A line has the right ascension in hours, the declination in degrees
and the year of the equinox.

```console
$ cat stars
17:17:07 43:08:12 2000
12:49 27:24
$ harwood galactic stars
  17:17:07.00   43:08:12.0  2000.00      68.3391   34.8601
  12:49:00.00   27:24:00.0  1950.00     303.0000   90.0000
```

**A line with no year is of 1950**, as in IRAF; for J2000 coordinates write the 2000. The
command says how many lines had none. From galactic, the third column is the year wanted for
the answer. `--no-print-coords` leaves only the result, for another program to read, and
`STDIN` reads the lines from the terminal.
