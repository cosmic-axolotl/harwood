Divides each spectrum of a flat by a smooth curve along the dispersion. The lamp's colour goes,
and the profile across the slit stays, with the pixels' sensitivities. Outside the apertures the
flat is 1.

```console
$ harwood apnormalize flat.fits nflat.fits --f-function spline3 --f-order 8
$ harwood apnormalize flat.fits nflat.fits --nfind 12 --fitspec
```

## What is done

1. The apertures are found, or taken from `--references`, sized and traced, as
   [apall](task:apall) does, and each spectrum is summed.
2. A smooth function is fitted to each spectrum (`--f-function`, `--f-order`, and the other
   `--f-` parameters). `--fitspec` opens each fit, for you to choose by eye; what you leave
   in one is where the next starts.
3. Each line of the aperture is divided by the curve's value there, for one pixel of the
   aperture's width. So the mean across the aperture is 1. With `--cennorm`, it is the centre
   that is 1.

A line whose level is below `--floor` is divided by the floor, so that an empty fibre does not
become noise as bright as the others.

## Before you trust it

- The default, a constant, is IRAF's, and leaves the lamp's colour in the flat. harwood warns
  when the curve is more than 5% away from the spectrum. Raise `--f-order` until it follows the
  lamp, but not the narrow features: what the curve takes is not corrected.
- Dividing by this flat takes out the profile too. Where the aperture's edge is faint the
  division is by a small number, and the noise there grows. When it is only the pixels'
  sensitivities you want, use [apflatten](task:apflatten).

## With IRAF

Ten cases agree with IRAF 2.18's to its single precision, with the dispersion along lines or
columns. The parameters of the spectrum's fit have an `f_` before IRAF's names, because
`order` and `niterate` are already other things in the same task; and IRAF's `threshold` is
`--floor`, because `--threshold` is the centring's. If the frame has a variance, it is divided
too.
