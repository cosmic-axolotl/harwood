Corrects spectra for the light the atmosphere takes, and does nothing else to them:

```console
$ harwood extinct n 1-40 nx
$ harwood extinct n 1-40 nx 1 --extinction 'onedstds$ctioextinct.dat'
```

Each pixel is multiplied by 10 to the 0.4 times the airmass times the extinction at its wavelength.
The spectra need a linear scale of wavelength, an exposure, and `AIRMASS` or what
[bswitch](task:bswitch) works it out from. `EX-FLAG` 0 says it was done, and such a spectrum is
only copied.

bswitch and [calibrate](task:calibrate) do this themselves. Use `extinct` when the sky is not to be
subtracted.

## Against IRAF

The same pixels. IRAF's runs `bswitch` on every `nr_aps` spectra, 2 unless told otherwise. If two
together are of one aperture it combines them without a word, and if they are out of order it
changes their numbers. Here it is one for one, in the order given, and there is no `nr_aps`.
