Makes a flat that has only each pixel's own sensitivity: the lamp's colour and the profile
across the slit are both taken off.

```console
$ harwood apflatten flat.fits pflat.fits --f-function spline3 --f-order 8 --gain 2 --readnoise 5
$ harwood apflatten flat.fits pflat.fits --nfind 12 --fitspec
```

## What is done

1. The apertures are found, or taken from `--references`, sized and traced, as
   [apall](task:apall) does.
2. The profile across the slit is modelled, smooth along the dispersion, as for the optimal
   extraction. This is why the gain and the read noise matter: they say which pixels count.
3. A smooth function is fitted to each spectrum (`--f-function`, `--f-order`).
4. The frame is divided by the curve times the profile. Outside the apertures, and where that
   model is not above `--floor`, the flat is 1.

## Before you trust it

- Look at the result. It should be close to 1 everywhere, without the shape of the spectra. A
  ridge along the trace means that the profile does not follow the spectrum: look at the trace,
  or try `--pfit fit2d`.
- Slow waves along the dispersion mean that `--f-order` is too low. The default, a constant, is
  IRAF's, and harwood warns when it is more than 5% away from the spectrum.
- In a frame with fringes the fringes stay, as they should: they belong to the pixels.

## With IRAF

Six cases agree with IRAF 2.18's to its single precision, with the dispersion along lines or
columns. The parameters of the spectrum's fit have an `f_` before IRAF's names, and IRAF's
`threshold` is `--floor`. If the frame has a variance, it is divided too.
