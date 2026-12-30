Takes a night of multifibre frames to calibrated spectra without the sky, in one
command.

```console
$ harwood dofibers obj1.fits,obj2.fits --apref flat.fits --flat flat.fits \
    --throughput twilight.fits --arcs1 arc1.fits,arc2.fits --apidtable fibres.dat \
    --fibers 12 --width 5 --minsep 6 --maxsep 13 --crval 5400 --cdelt 4
Set reference apertures for flat
Create response function flattwilightnorm.ms
...
Extract arc reference image arc1
Determine dispersion solution for arc1
Reidentify the other fibres of arc1
Extract object spectrum obj1
Assign arc spectra for obj1
Dispersion correct obj1
Sky subtract obj1: skybeams=0
```

## Say what each fibre is

`--apidtable` is a text file with the number of each fibre, its beam and its title:

```text
1 2 lamp
2 0 sky
3 1 NGC 4486
4 1 NGC 4478
5 1 broken
```

Beam 0 is the sky and beam 1 an object; use others as you like, and name them in
`--objbeams`, `--skybeams` and `--arcbeams`. Without a table, give the numbers:
`--skyaps 2,9,12`.

Every fibre in the table counts, the broken ones too. Where the gap between two spectra
is wider than `--maxsep`, a number is passed over, so that the others keep theirs. This
is what to check first: open `--apref` with [apedit](task:apedit) and see that a fibre
you know has its number. One wrong number near the edge moves all that follow, and every
object gets its neighbour's name.

## What is done

1. **The fibres** are found and traced on `--apref`, a frame bright in all of them,
   and used for every frame.
2. **The response** of each fibre is made from the flat and the twilight, as
   [msresp1d](task:msresp1d) does, and every spectrum is divided by it.
3. **The wavelengths** come from the first of `--arcs1`. The lines are identified in the
   middle fibre, and found again in the others and in the other arcs.
4. **Each object** is extracted, given the arcs before and after it, and put on the
   wavelengths of the first arc.
5. **The sky** is the average of the sky fibres, taken off the rest by
   [skysub](task:skysub), and kept in `sky<name>.fits`.

Instruments with their own version of this task: [dohydra](task:dohydra),
[doargus](task:doargus) and, for a star between two lamp fibres, [do3fiber](task:do3fiber).

Run the same command again and only what changed is made again, as with
[doslit](task:doslit).

## When the arc is not enough

The spectrograph may move between the arc and the exposure. Three ways to correct it:

- **Fibres lit by the lamp during the exposure**, `--arcaps` or `--arcbeams`. Their
  lines say how much it moved, and a straight line across the frame carries that to the
  other fibres. `--no-savearcs` leaves them out of the result.
- **Another lamp**, `--arcs2`, whose lines need no names: their wavelengths are read
  off the solution of the first arc, and later exposures of it give the shifts.
- **The sky's own lines**, `--skyalign`. The first object says where they are and the
  others are shifted to it. Without `--interactive` every peak above `--threshold` is
  taken, noise and absorption edges included; raise it until only sky lines are left, or
  mark them by hand.

## With IRAF

Twenty reductions IRAF 2.18 made, whole, agree. The extracted counts, the response and
the fibre numbers are the same to 5 parts in a million. After the wavelengths, the
objects agree to 1.5 parts in a thousand of their level at the worst pixel and typically
to 1 in 100 000. What differs:

- **With arc fibres and two arcs, IRAF gets the wavelengths wrong.** It writes the shift
  from the second arc over the one from the first, and adds it to both: in our test the
  sky lines of one object fell half a pixel off. Here each arc has its own shift, and they fall in
  place. With `savearcs=no` IRAF also takes the arc fibres out after the first arc, and
  the second is used without its shift.
- With `nsubaps` above 1, IRAF stops: it sums the parts of each fibre with a scombine
  that refuses the repeated numbers. Here they are summed.
- Without a table or `--skyaps`, no fibre is known to be sky: harwood asks before it
  starts.
- Your frames are only read, and the response, spectra and solutions are named without
  the table's name in the middle.
- `scattered` is not here. If light between the fibres matters, take it off the frames
  first, with [apscatter](task:apscatter). Nor are `splot` and `batch`; `--plan` is
  `listonly`.
