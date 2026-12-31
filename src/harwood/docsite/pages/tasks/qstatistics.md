The statistics of the part of an image that each amplifier read. It is
[imstatistics](task:imstatistics) over the sections that [quadsections](task:quadsections) writes:

```console
$ harwood qstatistics obj.fits
$ harwood qstatistics 'zero*.fits' --window biassec --fields image,npix,mean,stddev
```

With `--window biassec` it is a quick look at the bias level of each amplifier and at the noise,
and with zeros and `datasec` at whether one of them is worse than the others.

`--window` and `--section` are those of quadsections, and the rest those of imstatistics.

## Against IRAF

The same numbers. `reflect` and `duplicate` measure where they say; IRAF's are displaced, as told in
quadsections.
