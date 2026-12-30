Piles images up into one with an axis more: frames into a cube, spectra into an image.
[imslice](task:imslice) takes it apart, and [imjoin](task:imjoin) puts images end to end along
an axis they already have.

```example
title: Three frames in a cube
run: harwood imstack red/obj001.fits,red/obj002.fits,red/obj003.fits cube.fits
after: reduced
output: |
  size: 100 x 100 x 3
```

```console
$ harwood imstack @obj.lis cube.fits --title "NGC 6341, V" --pixtype real
```

The images are piled in the order they are given, and must have the same size; nothing is
padded. Nor is anything aligned: when the telescope moved between the frames, a star is at a
different place in each plane. [imalign](task:imalign) puts them in register first.

The stack has the first image's pixel type unless `--pixtype` says another. An integer one cuts
the fractions of the images that have them, and a warning says so.

The header is the first image's, and so are its coordinates. The new axis is a plain count: 1,
2, 3. The exposure times and dates of the other images are not in the stack: keep the list.
Planes cut from a cube get back the axis they had lost, which is right when they are stacked in
a row, one after the other.

Pixels and the cards of the world system are IRAF 2.18's.
