Takes off a frame the light scattered between its spectra: in an echelle, in a multifibre
frame, wherever there should be darkness between one spectrum and the next.

```console
$ harwood apscatter star.fits clean.fits --nfind 32 --minsep 6
$ harwood apscatter star.fits clean.fits --references flat --scatter light.fits
```

## What is done

1. The apertures are found, or taken from `--references`, and traced, as
   [apall](task:apall) does.
2. In each line, the pixels outside every aperture, and `--buffer` pixels away from it,
   are fitted by a smooth function (`--function1`, `--order1`). It says how much light there
   is under the spectra.
3. The fits of all the lines are smoothed along the dispersion (`--function2`,
   `--order2`), because the scattered light changes slowly.
4. The result is taken off the whole frame.

The header gets an APSCATTE card, and harwood warns if you give it a frame that already
has one.

## Before you trust it

- Ask for `--scatter` and look at the image. It must be smooth, and show nothing of the
  spectra. If it does, the apertures are narrow and the wings of the profiles were taken for
  scattered light: widen `--lower` and `--upper`, or raise `--buffer`.
- `--order1` and `--order2` start at 1, a single gentle piece. Real scattered light usually
  needs more. Raise them until the space between the spectra comes out flat around zero,
  and stop there.
- The upper rejection is tighter than the lower (2 against 5 sigmas) on purpose: what is
  left of a spectrum between the apertures is always bright, never dark.
- Where the spectra touch there is nothing to fit, or only a few pixels at one end of the
  frame. The function then goes on across the rest, and can reach half a million counts of
  light that is not there. IRAF takes it off without a word; harwood warns. Narrow the
  apertures with a higher `--ylevel` until there are free pixels between them.

`--fitscatter` and `--fitsmooth` open the two fits, for you to choose by eye.

## With IRAF

Six cases agree with IRAF 2.18's to its single precision, with the dispersion along
lines or columns. What differs:

- With `--no-smooth`, IRAF takes the positions of the free pixels again only when their
  number changes. When a spectrum moves one pixel and the number stays, the values of that
  line are fitted at the positions of an earlier one, which moved the result by up to a few
  counts in our frames. Here each line has its own.
- The result is another file; your frame stays as it was.
