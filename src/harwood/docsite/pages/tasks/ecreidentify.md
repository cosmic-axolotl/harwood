Carries the solution of an echelle arc, made by [ecidentify](task:ecidentify), to the
night's other arcs.

```console
$ harwood ecreidentify arc2.ec,arc3.ec arc1.ec
```

Each line of the reference is looked for in the same order of the new arc, within
`--cradius` pixels and at least `--threshold` counts high, and the surface is fitted again
to those found. With `--no-refit` the surface stays as it was, and only its shift is
measured: use it when the new arc has few lines, or they are weak.

## The shift

If the spectrograph moved by more than `--cradius`, say by how much with `--shift`, in
order × wavelength. `--shift INDEF` finds it from the peaks of the arc.

## The log

```text
          Image    Found     Fit Pix Shift  User Shift  Z Shift      RMS
        arc2.ec    38/41   37/38       1.08        8.17  1.51E-5   0.0187
```

**Found** is how many of the reference's lines were there, and **Fit** how many the fit
kept. **Pix Shift** is how far the spectrum moved. **User Shift** and **RMS** are in order ×
wavelength: divide by the order's number for Angstroms. Here 8.17 in order 109 is 0.07
Angstroms.

An arc that loses many lines, or whose shift jumps from its neighbours', is the one to
look at.

## With IRAF

The log and the records agree with IRAF 2.18's, with a shift given, with none, and with one
to be found, refitting or not. One rule is different: with `--no-refit`, the lines
the reference's fit had rejected do not count in the shift, as in [reidentify](task:reidentify) and
IRAF's own `identify`. IRAF counts them here, and an arc measured against itself has a shift.
