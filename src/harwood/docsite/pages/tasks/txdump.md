IRAF's `txdump`: the fields asked for, one line per star, from a text catalogue --
what [phot](task:phot), [nstar](task:nstar) or [allstar](task:allstar) write. It is the
way from a photometry file to a list a plot or a spreadsheet reads, and what it prints
is IRAF's, to the space.

```example
title: Number, position and magnitude of the bright stars
after: found
run:
  - harwood phot red/obj001.fits obj001.coo obj001.mag --apertures 4,6 --annulus 10 --dannulus 5 --epadu 2 --zmag 25 --exposure EXPTIME --format iraf
  - harwood txdump obj001.mag id,xcenter,ycenter,mag[1] --expr "mag[1] < 18"
```

| | |
|---|---|
| fields | names as they are in the file, in the order wanted. `mag` is every aperture, `mag[2]` the second, `*center` every name that ends so |
| `--expr` | which stars: `mag[1] < 18 && merr[1] != INDEF`; `yes`, the default, is all |
| `--headers` | print the field's names and units before |
| `--parameters` | with the headers, the `#K` parameters too |

A field not in the file is an error here; IRAF prints the lines without it. A star
measured in fewer apertures than were asked for has `INDEF` in the missing ones.

For a table use [tbdump](task:tbdump), and for either [pdump](task:pdump).
