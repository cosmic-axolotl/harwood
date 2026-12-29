Measures how much light each fibre lets through, to divide the spectra by.

```console
$ harwood msresp1d flat.fits resp.fits --throughput twilight.fits --fitflat
Extract flat field flat.fits
Fit and ratio flat field flat.fits
Extract throughput image twilight.fits
Correct flat field to throughput image
Create the normalized response resp.fits
Average aperture response:
1.  1.032118
2.  0.928763
...
$ harwood sarith field.ms.fits / field_f.ms.fits --input2 resp.fits
```

No two fibres of an instrument are alike, and the sky can only be subtracted once
they have been made so. The response has two parts, and each has its best source:

- **The detail along each spectrum**, from the lamp, `flat`. `--fitflat` divides it by
  a smooth fit to the mean of all the fibres, so that the lamp's own colours do not go
  into your spectra.
- **The level of each fibre**, from something that lights them all alike: the
  twilight sky, in `--throughput`. A lamp in the dome seldom does. It can also be a
  text file, with an aperture and its throughput on each line.

Either can be used alone; write `""` for the flat to use none. The response is
divided by its mean.

A frame is extracted here, with the apertures of `--apreference` -- the flat's own,
if you do not say -- and your project's settings for [apall](task:apall). Run apall
on the reference first, to find and trace its apertures. A file of spectra is used
as it is.

## With IRAF

The pixels are IRAF 2.18's, to the last bit, from spectra already extracted, and to 2
parts in a million when it extracts them. What differs:

- IRAF uses `flat.ms` if there is one, even one made from an older flat, and does not
  say so. Here you name what is used.
- The level is matched by aperture number. IRAF matches by line, and when the flat and
  the sky do not have the same apertures the levels go to the wrong fibres. Here it is
  an error.
- An aperture missing from the throughput file gets 1 with a flat and 0 without, as in
  IRAF, but harwood warns: dividing by 0 loses the spectrum.
- `--interactive` and `--edit` are off unless asked for.
