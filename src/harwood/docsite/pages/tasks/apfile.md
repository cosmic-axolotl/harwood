[mkapfile](task:mkapfile) for photometry that did not come from apphot or
daophot: the same curve of growth, read from text files of your own, a star a
line. Read that page for the model, the keys and the output files.

```console
$ harwood apfile mine.txt "1,2,3,4,5,6,7,8,28,48" 20 night.apercors \
      --magfile night.mags
```

The second argument says in which column each quantity is, ten numbers in this
order:

| | quantity |
|---|---|
| 1 | image name |
| 2, 3 | x, y |
| 4 | filter |
| 5 | exposure time |
| 6 | airmass |
| 7 | time of observation |
| 8 | radius of the first aperture |
| 9 | magnitude in the first aperture |
| 10 | its error |

The third argument is the number of apertures, and the columns of the other
apertures follow the first's: with 20 apertures and the numbers above, the
radii are in columns 8 to 27, the magnitudes in 28 to 47 and the errors in 48
to 67. A 0 is a quantity the files do not have; without the airmass, 1.25 is
used and said. A line with a word where a number goes, or too short, is left
out. Magnitudes that were not measured are `INDEF`.

Seven runs in IRAF 2.18 give the same corrections, best magnitudes and log, line
for line. IRAF's apfile differs in two ways:

- its own default for `largeap`, 0, is refused by its parameter file, and it
  stops unless the last aperture is named; here 0 is the last one, as in
  mkapfile;
- when the stars of an image are not together -- in two files, or mixed with
  other images' -- its sort swaps magnitudes with errors and the fit does not
  converge. harwood gives what the same stars give in order.
