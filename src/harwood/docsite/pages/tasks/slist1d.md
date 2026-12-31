Lists spectra kept one to a file, a line each: object or sky, exposure, pixels, title.

```console
$ harwood slist1d n 1-8
$ harwood slist1d n 1-8 --long-header
$ harwood slist1d 'n.*.fits' ""
```

```
[n.0001]:o   60s   96pts   star 1
[n.0002]:s   60s   96pts   star 1
```

`--long-header` gives the aperture, the airmass, the wavelengths, the times, the place, and the
flags of what was done: -1 is not done.

| flag | |
|---|---|
| `df` | terms of the dispersion in the header ([coefs](task:coefs)) |
| `qf` | it is a flat, of this order ([flatfit](task:flatfit)) |
| `qd` | 0, divided by the flat ([flatdiv](task:flatdiv)) |
| `co` | 0, 1 or 2, the counts missed were corrected ([coincor](task:coincor)) |
| `dc` | 0, linear in wavelength; 1, logarithmic ([dispcor](task:dispcor)) |
| `ex` | 0, extinction corrected ([extinct](task:extinct)) |
| `bs` | 1, beam switched ([bswitch](task:bswitch)) |
| `ca` | 0, in flux ([calibrate](task:calibrate)) |
| `sm` | smoothed, by the programs at the telescope |

For files with several apertures use [slist](task:slist).

## Against IRAF

The same lines.
