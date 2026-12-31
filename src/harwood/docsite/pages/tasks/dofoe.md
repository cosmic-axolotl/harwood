Takes a night of fibre-fed echelle frames to spectra with wavelengths in one command.

```console
$ harwood dofoe star1.fits,star2.fits --apref flat.fits --flat flat.fits \
    --arcs arc1.fits,arc2.fits --norders 32 --width 5 --interactive
```

Made for a spectrograph with two fibres: one carries the star, and the other the arc lamp,
during the same exposure. With a single fibre, give `--arcaps ""`,
or half of the orders will be taken for the arc's. If the light comes
through a slit, the task is [doecslit](task:doecslit).

## The second fibre

Each order appears twice in the frame, once for each fibre. `--arcaps` says which
apertures are the arc's: `2x2`, unless you say otherwise, is every second one from the
second. `--norders` counts orders and not apertures, so 12 orders with two fibres make 24
apertures.

The arc frames have the lamp in both fibres. In a star's frame, the lamp in the second
fibre says how far the spectrograph moved since the arc, and the star's wavelengths are
corrected by it. That is worth a lot for radial velocities, where a tenth of a pixel
matters.

## What is done

1. **The orders** are found and traced on `--apref`, usually the flat.
2. **The response**: the flat's spectra over their own smooth shape (`--f_function`,
   `--f_order`), kept in `<flat>norm.ec.fits`. Every spectrum is divided by it.
3. **The wavelengths** come from the first arc, whose lines are marked by hand in
   [ecidentify](task:ecidentify). [ecreidentify](task:ecreidentify) carries them to the arc
   fibre and to the other arcs.
4. **Each object** is extracted, the shift of its arc fibre is measured against the arcs
   before and after it, and [dispcor](task:dispcor) puts it on the wavelengths of the first arc.

`--background scattered` takes off the light between the orders, by
[apscatter](task:apscatter). `--solution` starts from an arc of another night, and then no line
has to be marked: see [doecslit](task:doecslit).

## With IRAF

Six reductions IRAF 2.18 made agree to 5 parts in a thousand of the level at the worst
pixel, and typically to 1 in ten thousand, once the first difference below is allowed for. What differs:

- **With two arcs and the arc fibre, IRAF gets the wavelengths wrong.** Its dispcor adds the
  shift measured against the second arc to the first arc's solution, and leaves the second
  with none. Here each arc has its own. In our test it put one of the two objects a tenth
  of a pixel off. With one arc, or with no arc fibre, the two agree.
- Your frames are only read. IRAF takes the scattered light off your own files.
- `--interactive` is off unless asked for. Without it and without `--solution`, harwood
  stops at the first arc and says how to go on.
- `splot` and `batch` are not here; `--plan` shows what would be done, as `listonly`
  does.
