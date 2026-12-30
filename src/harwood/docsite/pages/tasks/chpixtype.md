Stores images in another pixel type: real ones as short to save space, integers as real
before a calculation that has fractions.

```example
title: A reduced frame in two bytes a pixel
run: harwood chpixtype red/obj001.fits small.fits short
after: reduced
output: |
  Image: red/obj001.fits (real) -> Image: small.fits (short)
```

```console
$ harwood chpixtype 'n1*.fits' real/ real --oldpixtype ushort
```

`--oldpixtype` converts only the images that have that type and leaves the others where they
are, not copied; the lines printed say which.

## What an integer cannot hold

An integer type has no fractions: they are cut, not rounded, so 2.9 becomes 2 and -2.9 becomes
-2, as in IRAF. And it has an end:

| type | from | to |
|---|---|---|
| `short` | -32768 | 32767 |
| `ushort` | 0 | 65535 |
| `int`, `long` | about -2.1e9 | about 2.1e9 |

A pixel beyond it gets the nearest number the type holds, and a warning says how many did. In
IRAF it wraps round instead: 40000 stored as short is -25536, with no word about it.

[imcopy](task:imcopy) changes the type of what it copies with `--pixtype`.

Checked pixel for pixel against IRAF 2.18, between every pair of its real, double, short,
ushort and int images. Its complex type is not in FITS files, and not here.
