IRAF's `ccdtime`: how long to expose, how faint one gets, or with what signal to noise, for a
star with this telescope, detector and filters. Give two of `--time`, `--magnitude` and
`--snr`, and `INDEF` for the third.

```example
title: The time for a signal to noise of 50 at V = 21, in three filters
run: harwood ccdtime 0.9m t2ka --magnitude 21 --snr 50 --f1 B --f2 V --f3 R --f4 "" --f5 "" --phase 7
```

```example
title: The telescopes and detectors there are
run: harwood ccdtime
output: |
  Entries for telescope in database ccdtime$kpno.dat:
```

The last columns are the three noises, of the star, of the sky under it and of the readout.
The largest says what to do: if it is the CCD's, one long exposure is better than several
short; if it is the sky's, wait for the new Moon (`--phase` is its age in days, 14 the full)
or go to a redder filter.

## The tables

`--database` is `kpno` or `ctio`, as IRAF has them, or a file of yours in the same format.
**The numbers are of the 1990s**: those instruments are gone, and the tables serve as models.
For yours, copy an entry and put in the aperture (m), the scale (arcsec/mm), the pixel
(microns), the quantum efficiency in each filter, the readout noise and the dark current:

```console
$ cat mine.dat
telescope = "0.6m"
    aperture = 0.6
    scale = 25.5
    transmission = 0.8

detector = "andor"
    pixsize = 13.5
    rdnoise = 6
    dark = 0.001
    V = 0.9

filter = "V"
    extinction = 0.15
    mag = 20
    star = 36.2
    sky0 = 21.0
    sky1 = -0.0153
    sky2 = -0.00838
$ harwood ccdtime 0.6m andor --database mine.dat --time 300 --magnitude 18 --snr INDEF --f1 V --f2 "" --f3 "" --f4 "" --f5 ""
```

Filters are looked up in their own case: `V`, and not `v`.
