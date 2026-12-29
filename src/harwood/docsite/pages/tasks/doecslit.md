Takes a night of slit echelle frames to calibrated spectra in one command.

```console
$ harwood doecslit star1.fits,star2.fits --arcs arc1.fits,arc2.fits --norders 32 \
    --width 6 --background scattered --interactive
```

Use it for an echelle whose light comes through a slit. If it comes through a fibre, or
through two, the task is [dofoe](task:dofoe).

The frames come already without bias and with the bad pixels fixed, from
[ccdproc](task:ccdproc).

## What is done

1. **The orders** are found and traced on `--apref`, a frame bright in all of them. The
   other frames start from there.
2. **The scattered light** is taken off with `--background scattered`, by
   [apscatter](task:apscatter). With `median`, `average`, `minimum` or `fit`, what is taken off
   is the sky beside each order.
3. **The wavelengths** come from the first arc. An echelle's lines are marked by hand, in
   [ecidentify](task:ecidentify), and [ecreidentify](task:ecreidentify) finds them again in the
   other arcs, extracted through each object's own pixels.
4. **Each spectrum** goes to the wavelengths of the first arc by [dispcor](task:dispcor),
   the arcs before and after it weighted by time.
5. **The flux**, with `--fluxcal` and `--standards`, has a sensitivity for each order,
   because the blaze makes each a curve of its own.

The result is a `<name>.ec.fits` for each object, one table per order.

## Marking the lines only once

The first time, use `--interactive`: the arc opens for you to mark. The solution stays in
`database/ec<arc>.ec`, and the same command does not ask again.

On another night with the same setup, copy that file to the new night's `database/` and
give its name:

```console
$ harwood doecslit star3.fits --arcs arc7.fits --solution arc1.ec
```

The first arc starts from it, with no line to mark, and `--interactive` is not needed.
Look at the line it prints: many lines found and an RMS like the old one's mean that it
worked.

## Running it again

Change something and give the same command: only what depends on it is made again, as in
[doslit](task:doslit). `--redo` starts from nothing.

## With IRAF

Six reductions IRAF 2.18 made, whole, agree to 5 parts in a thousand of the level at the
worst pixel, and typically to 1 in ten thousand. What is left is IRAF's single precision:
it puts the spectra on the first arc's wavelengths rounded to 0.0005 Angstroms. What differs:

- Your frames are only read. IRAF takes the scattered light off your own files.
- `--interactive` is off unless asked for. Without it and without `--solution`, harwood
  stops at the first arc and says how to go on.
- `splot`, `quicklook` and `batch` are not here; `--plan` shows what would be done, as
  `listonly` does.
