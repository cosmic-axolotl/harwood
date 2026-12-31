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
- **A line the fit rejected does not count in the shift.** IRAF's echelle version counts it, and
  what was wrong with it goes in as if the spectrograph had moved. With a real arc of HARPS, IRAF
  gives 10 m/s to an arc measured against itself; here it is 0.003. Its `identify` does leave
  those lines out.
- Your frames are only read. IRAF takes the scattered light off your own files.
- `--interactive` is off unless asked for. Without it and without `--solution`, harwood
  stops at the first arc and says how to go on.
- `splot` and `batch` are not here; `--plan` shows what would be done, as `listonly`
  does.

## On a real instrument

HARPS, at the ESO 3.6 m, is made for this: the star in one fibre and thorium in the other. On the
night of 2004 November 26, its red CCD gave 26 orders and 52 apertures, all found with
`--norders 26` and `--width 5`. From 14 lines marked, 342 were fitted in the star's fibre, with
0.001 Å of scatter. In three exposures of τ Ceti the arc's fibre says the spectrograph had moved
1 to 2 m/s since the arc, and the star's velocity is the same in all three to 3 m/s.

IRAF 2.18 was run whole on the first of them. The shift is IRAF's when the rejected lines are
counted as it does, and the flux agrees to 0.0003. The wavelengths agree to 0.0003 Å with the same
solution, which is how finely IRAF writes the ends of an order.

**Do not trust an order beyond its lines.** With IRAF's 100 lines, two fits that agree to 0.00003 Å
at the lines are 0.02 Å apart at the red end, where there are none.

Number the orders with care in a CCD like that one, with only 26 of about 100. One order off, the
fit still looks good on its own: 0.006 Å, against 0.001. See [ecidentify](task:ecidentify).
