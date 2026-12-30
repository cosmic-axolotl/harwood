Takes a star's spectrum, with the lamp in a fibre on each side of it, to wavelengths in
one command.

```console
$ harwood do3fiber star1.fits,star2.fits --apref flat.fits --flat flat.fits \
    --arcs arc1.fits,arc2.fits --width 6 --crval 5400 --cdelt 0.1
```

Made for the coudé spectrograph of Kitt Peak: three fibres, the star in the middle one and
the lamp in the other two during the same exposure. It works for any spectrograph with
a few fibres like that. `--fibers` says how many, and `--arcaps` which have the lamp, `1,3`
unless you say otherwise.

## The lamp beside the star

The arc frames have the lamp in all three fibres. In the star's frame, the lamp on each
side says how far the lines moved since the arc, and a straight line between the two gives
it for the star. That is worth a lot for radial velocities, where a tenth of a pixel
matters.

The lamp's fibres are left out of the result. `--savearcs` keeps them, to see how good the
wavelengths are.

## The apertures follow the star

The fibres are found and traced on `--apref`. For each object they are moved, all by
the same amount, to where its spectra fall; `--no-recenter` leaves them where they were.

`--edit` opens each object's apertures in the window of [apedit](task:apedit). What you
leave there is kept in `database/`, and used if the object is extracted again.

There is no sky here: take it off with [skysub](task:skysub), or use
[dofibers](task:dofibers), which has all the other choices.

## With IRAF

Four reductions IRAF 2.18 made: three agree, whole, to 3 parts in a thousand of the level
at the worst pixel. The fourth has two arcs, and there IRAF is wrong:

- **With two arcs, IRAF gets the wavelengths wrong.** It takes the lamp's fibres out after
  the first arc, and the second is used without its shift. With `savearcs=yes` it does
  use both shifts, but writes the second over the first and adds it to both arcs. Here
  each arc has its own. With one arc the two programs agree.
- `objaps` is not here: IRAF asks for it and does not use it.
- Your frames are only read. `splot` and `batch` are not here; `--plan` shows what would
  be done, as `listonly` does.
