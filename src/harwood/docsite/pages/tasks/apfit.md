Models the spectra of a frame, and writes the model, what is left without it, or the frame
divided by it.

```console
$ harwood apfit star.fits rest.fits --gain 2 --readnoise 5
$ harwood apfit star.fits model.fits fit --background fit
$ harwood apfit star.fits ratio.fits ratio --background fit
```

The model is the spectrum times its profile across the slit, the same one the optimal
extraction of [apall](task:apall) uses. It is smooth along the dispersion, so it does not know
about what a single pixel does.

- **`difference`**, the default: the frame less the model. Cosmic rays, sky lines and a faint
  neighbour are left standing. The sky is left too: only the star is taken off.
- **`fit`**: the model itself, with zero outside the apertures.
- **`ratio`**: the frame over the model plus its sky. It is the sensitivity of each pixel, where
  the star is bright enough to say. Where the model is not above `--floor`, and outside the
  apertures, it is 1.

## Before you trust it

- The difference is the best way to see if an extraction is good. Along the trace there should
  be only noise. A bright line beside a dark one, side by side, says that the trace is off.
- `--clean` keeps cosmic rays out of the model, so that they appear whole in the difference.
- A wide absorption line or a very tilted spectrum may ask for `--pfit fit2d`.

## With IRAF

Fifteen cases agree with IRAF 2.18's to its single precision, or to one part in seven hundred
with `--pfit fit2d`, whose equations are harder. IRAF's `threshold` is `--floor`.
