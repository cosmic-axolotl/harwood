Takes a night of Hydra frames to calibrated spectra without the sky, in one command.

```console
$ harwood dohydra gal1.fits,gal2.fits --apref flat.fits --flat flat.fits \
    --arcs1 arc1.fits --apidtable fibres.dat --fibers 88 --width 5 \
    --minsep 4 --maxsep 7 --crval 5400 --cdelt 1.4
```

It is [dofibers](task:dofibers) with the defaults of IRAF's hydra package, and that page
says how the fibres are named, what is done and in what order. What is Hydra's own is here.

## The fibres' names from the header

Hydra writes what each fibre was on in the frame's header, one `SLFIB` keyword for each:
the fibre, its beam, its position and its title. Give the frame itself as the table:

```console
$ harwood dohydra gal1.fits --apref flat.fits --apidtable gal1.fits
```

Beam 0 is the sky and 1 an object. Fibres that are broken or on nothing have beam -1:
they are counted, so that the others keep their numbers, and no spectrum is made of them.

**Look at a fibre you know before trusting the names.** The numbers are given in order,
from one edge of the frame. If the first fibre of the table is dark in `--apref`, all the
names move by one, and nothing warns of it. This happens with real frames: in a night of
2008 at the WIYN telescope the table begins with a fibre for the lamp, which the flat does
not light. The broken fibres tell: their gaps must fall where the table says. If they do
not, copy the table to a text file without the dark fibre, and give that file.

## Lamps that light half of the fibres

When one exposure of the lamp reaches only some of the fibres, take two, and say in
a file which fibres of the first come from the second:

```text
arc1 arc1b 2,4,6-10
```

Give it as `--arcreplace`. The other exposure must also be in `--arcs1`.

## Finding the lines by themselves

Without `--interactive` the lines of the arc are found by comparison with `--coordlist`.
A list with hundreds of faint lines makes that slow, and it may fail. A list of the
thirty strongest, and a `--threshold` that leaves only them, works better.

## With IRAF

Four reductions IRAF 2.18 made agree, whole, to 1 part in a thousand of the level at the
worst pixel, but for one pixel of one sky, where a value at the limit of the rejection is
kept by one and not by the other. So does one exposure of a night at WIYN, with 80 fibres
on the Coma cluster: the extracted flat to 1 part in 100 000, and the same 28 arc lines.
What differs, besides what [dofibers](task:dofibers) lists:

- With `--arcreplace` and a table, IRAF saves the arc with its replaced fibres under
  another name, and the arcs after it lose those fibres. Here they keep them.
- A file for `--arcreplace` that names an arc or a fibre that is not there is refused.
