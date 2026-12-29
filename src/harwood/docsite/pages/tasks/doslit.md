Takes a night of long-slit frames to extracted spectra, in wavelength and, with standard stars,
in flux, in one command.

```console
$ harwood doslit 'sp0019.fits,sp002[0-4].fits' --arcs sp0018.fits,sp0025.fits --width 6 \
    --crval 4560 --cdelt -0.225 --coordlist 'linelists$thorium.dat' --observatory kpno \
    --i-function chebyshev --i-order 3 --i-niterate 5 --i-low 2.5 --i-high 2.5
Define apertures for sp0019
...
Extract arc reference image sp0018
Determine dispersion solution for sp0018
sp0018.ms: ap = 1, w1 = 4444.453, w2 = 4680.684, dw = 0.231145, nw = 1023
Extract spectrum sp0019
Assign arc spectra for sp0019
[sp0019] refspec1='sp0018 0.68366009'
[sp0019] refspec2='sp0025 0.31633991'
...
Dispersion correct sp0019
sp0019.ms: ap = 1, w1 = 4444.453, w2 = 4680.684, dw = 0.231145, nw = 1023
```

The frames must have had their bias, flat and bad pixels done, by
[ccdproc](task:ccdproc). Each step is another task, and you can run it alone when
something needs a closer look:

1. [apall](task:apall) finds the object on the slit, traces it and takes its light out
   with the sky subtracted.
2. The first arc is extracted through the same pixels, and
   [autoidentify](task:autoidentify) gives each pixel its wavelength. `--crval` and
   `--cdelt` say where to look: the wavelength in the middle, and the step of a pixel.
3. [refspectra](task:refspectra) chooses the arcs before and after each exposure, and
   [reidentify](task:reidentify) finds the first arc's lines in them.
4. [dispcor](task:dispcor) puts every spectrum on the wavelengths of the first arc.
5. With `--fluxcal` and `--standards`, [standard](task:standard) and
   [sensfunc](task:sensfunc) measure the instrument, and [calibrate](task:calibrate)
   gives flux. `--extcor` corrects the extinction. Both are off unless asked for.

Everything is written to the reduction directory (`--database`): a `<name>.ms.fits` for
each object, and in `database/` the apertures and the solutions, which you can open.

## Running it again

Change something and give the same command: only what depends on it is made again. Edit
the apertures of one object with `apedit`, and that object alone is extracted; identify
the first arc again, and every spectrum goes through dispcor. `--redo` starts from
nothing.

Look at `rms` on the solution and at the warnings before you trust the result. A line
list that does not belong to the lamp can still give a solution, and it is wrong.
`--interactive` opens each step in its window.

## With IRAF

Eighteen reductions IRAF 2.18 made, whole, agree: the extracted counts to 3 parts in a
million, and after the wavelengths and the flux typically to 2 in 100 000, and to 6 in
10 000 at the edge of a line, where IRAF inverts the wavelengths to 0.0001 pixel. On a
real night of 1992, coudé spectra with a thorium lamp, both keep the same 120 lines and
give each arc the same weight. What differs:

- Your frames are only read. IRAF writes times, airmasses and arcs into their headers.
- IRAF decides what is up to date by which files exist, and you tell it with `redo` and
  `update`. harwood keeps in each spectrum what it was made from.
- Without times in the headers IRAF stops at the first frame. harwood warns, and writes
  no spectrum that has no arc.
- `--interactive` is off unless asked for. IRAF asks at every step.
- `splot`, `quicklook` and `batch` are not here; `--plan` shows what would be done, as
  `listonly` does.
