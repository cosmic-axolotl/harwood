Adds the spectra of a lamp, aperture by aperture, fits a smooth curve to each sum and divides by
it. What is left is how the sensitivity goes from pixel to pixel, which [flatdiv](task:flatdiv)
then takes out of the others:

```console
$ harwood flatfit lamp 1-20 flat
$ harwood flatfit lamp 1-20 flat --order 8 --niter 3 --ngrow 1
$ harwood flatfit lamp 1-20 flat --interact
```

The flats are `flat.0000` for aperture 0 and `flat.0001` for aperture 1. The counts missed are
corrected first, as [coincor](task:coincor) does, unless they were already or `--no-coincor` is
given. That correction is for the IIDS: for any other detector give `--no-coincor`, or its own
`--ccmode` and `--deadtime`.

With `--interact` the fit to the first aperture is shown, and what you settle on is used for the
others too; `--all-interact` shows them all. The keys:

| key | |
|---|---|
| `f` `e` | the sum and its fit, or what the fit leaves, as a fraction |
| `o` | another order; the rejected pixels come back |
| `l` `u` `s` | another lower limit, upper limit, or both, in sigmas, and reject again |
| `i` `n` | reject once more, or so many times |
| `r` | start again, with all the pixels |
| `q` | done |
| `I` | stop, and write nothing more |

Red crosses are the pixels left out. `--cursor` takes the keys from a file, `x y wcs key` a line,
with the value after `o`, `l`, `u`, `s` and `n`: `20 1 1 o 8`.

## Against IRAF

The same pixels, the same status lines and the same keys. In IRAF `--interact` is on unless told
otherwise; here it is off.

IRAF's `irs` package has this task with other defaults: `--order 1 --lower 100 --upper 100
--no-coincor`.
