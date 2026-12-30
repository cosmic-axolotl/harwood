IRAF's `astcalc`: a calculator that knows sexagesimal numbers, dates, sidereal times,
precession and airmasses, and that can read and write image headers. A statement is
`name = expression`, or an expression alone for what it does, as `print`.

```example
title: The sidereal time at Kitt Peak, and an airmass
run: harwood astcalc --do 'st = mst ("1992-05-24", 7:30, obsdb ("kpno", "longitude")); print (sexstr (st, 1)); print (airmass (17:17:07, 43:08:12, st, obsdb ("kpno", "latitude")))'
```

Give the statements in one of three ways: `--do`, separated by `;`; a file, one a line, with
`#` for comments; or typed at the prompt that `harwood astcalc` alone opens, where a
statement that fails is said and the next one waited for. `quit` or Ctrl-D ends it.

```console
$ cat visit.cl
ep = epoch (imget ("DATE-OBS"), imget ("UT"))
print ($I, "  ", format ("%.4f", ep))
if (ep < 1992.5)
    printf ("%s was taken before July\n", $I)
endif
$ harwood astcalc visit.cl --images obj*.fits
```

## The functions

- text: `print (value, ...)`, `printf (format, value, ...)`, `format (format, value)`,
  `error (message)`;
  `scan (string, "x", "y")` and `fscan ("x", "y")` put the words of a string, or of the
  table's next line, in variables
- angles: `sexstr (number, digits)`, `arcsep (ra1, dec1, ra2, dec2)` in arc seconds,
  `precess (ra, dec, epoch1, epoch2)`, and `ra_precess` and `dec_precess` for one of the two
- times: `julday (date, ut)`, `epoch (date, ut)`, `mst (date, ut, longitude)`, and the
  clock's `$D` and `$T` (local), `$GMD`, `$GMT` and `$GMDT` (Greenwich)
- airmass: `airmass (ra, dec, st, latitude)`, `eairmass (ra, dec, st, exptime, latitude)`
  through the exposure, and `obsdb (observatory, parameter)`
- headers, with `--images`: `imget (keyword)`, `imput (keyword, value)`, `imdel (keyword)`
- parameters: `clget ("task.name")`, of a harwood task or given with `--define`; `clput`
  holds until the task ends
- and the arithmetic, the functions and the `? :` of [hedit](task:hedit)'s expressions

With `--images` the statements run once for each, and `$I` is its name; with `--table`, once
for each line, which `fscan` reads.

## What is not as in IRAF

`$D` has the day and the month in their places (IRAF exchanges them); a `#` between quotes is
text; a logical keyword can be read, as 1 or 0. What `imput` and `imdel` change is noted in
the header's HISTORY.
