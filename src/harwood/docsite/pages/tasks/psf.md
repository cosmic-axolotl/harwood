IRAF's `psf`, ported: it builds the point spread function from the stars
of a PSF star list -- [pstselect](task:pstselect)'s `.pst` -- and writes it
as an image that [peak](task:peak), [group](task:group),
[nstar](task:nstar), [allstar](task:allstar), [substar](task:substar),
[addstar](task:addstar) and [seepsf](task:seepsf) read. The PSF has two
parts:

- **an analytic function**, `--function` (gauss, lorentz, moffat15,
  moffat25, penny1, penny2), fitted to all the PSF stars at once within
  `--fitrad`. A comma list, or `auto` for all six, tries each and keeps the
  one with the smallest scatter;
- **lookup tables** of what the function leaves, on a grid twice as fine
  as the pixels out to `--psfrad`: one for a PSF constant over the frame
  (`--varorder 0`), three for one varying linearly (1), six for
  quadratically (2). `--varorder -1` is the function alone.

```console
$ harwood psf m92010.fits m92010.mag m92010.pst --psfrad 9 --fitrad 2.5 --function auto
Trying function moffat25 norm scatter = 0.02563407
...
Best fitting function is moffat25

Analytic PSF fit
    Function: moffat25  X: 158.5  Y: 254.  Height: 10405.54  Psfmag: 12.816
    Par1: 1.225679  Par2: 1.463507  XYterm: 0.04476441  Moffat: 2.5

Computed 1 lookup table(s)
```

Besides the PSF image it writes the stars it used (`.pso`) and the `.psg`
group file: each PSF star with the neighbours close enough to spoil its
fit. That file is the way to a cleaner PSF -- fit the groups with
[nstar](task:nstar), take the neighbours out with
[substar](task:substar) `--exfile` the `.pst`, and run psf again on the
cleaned image.

## Choosing the stars by hand

IRAF's psf is interactive: you look at each star and keep or drop it.
harwood reads the same keys from a cursor file, `--icommands`, as IRAF does
when it is run with one -- `:a 65` adds star 65, `x y 1 a` the star
nearest a position, `:function moffat25` or `:psfrad 9` changes a
parameter before the fit, `f` fits, `w` writes. The `.pst` is then
optional. The answers are IRAF's, including what it does not do in this
mode: `d` only says the star was saved.

## Saturated stars

With `--saturated`, the saturated PSF stars are fitted by their wings with
the PSF made without them, and the tables are made again with them at half
weight -- what IRAF does to get bright stars into a PSF of a crowded field.
