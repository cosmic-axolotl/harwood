Combines long-slit frames after matching them in slit position and wavelength.

```console
$ harwood lscombine n1,n2,n3 ngc660.fits --reject crreject --gain 2 --rdnoise 5 \
      --scale exposure --weight exposure
  combine = average, scale = exposure, zero = none, weight = exposure
  reject = crreject, mclip = yes, nkeep = 1
  ...
                Images     Exp  Scale Weight
                    n1   900.0  1.000  0.200
                    n2  1800.0  0.500  0.400
                    n3  1800.0  0.500  0.400
```

The frames come from [transform](task:transform), so each knows what wavelength and
what slit position its pixels have. lscombine puts them all on one grid and then
does what [imcombine](task:imcombine) does, with the same rejections, scales and
weights.

## The grid

It runs from the smallest to the largest coordinate of all the frames, in the
finest step of any. `--x1`, `--x2`, `--dx`, `--nx` and the same for y set what you
want of it. If every frame is on the grid already, none is interpolated.

The counts of a pixel are kept: a step twice as wide has twice the counts. A pixel
that a frame does not reach is left out for that frame, and one that none reaches
gets `--blank`.

**If the object moved along the slit between exposures**, the pixels do not match,
even with the wavelengths right. Transform does not know about it: correct CRVAL of
the slit's axis with hedit, or give transform a fit of the slit.

Reject cosmic rays before you interpolate when you can, with
[cosmicrays](task:cosmicrays): spread over its neighbours, one is harder to reject.

## Bad pixels

The DQ of each frame is moved with it, and what it flags is left out; so does its
variance move, though not the correlation that interpolating makes between
neighbours. `--masktype goodvalue` uses instead the mask that BPM names, and
`none` uses every pixel.

## With IRAF

The pixels are IRAF 2.18's, to the last bit, and so are the log, the sigma image and
the masks. What differs:

- **More than ten frames, with scales, zeros or weights from a file.** IRAF reads
  its temporary images back in the order of their names, 0, 1, 10, 11, 2, and the
  third frame's scale goes to the eleventh. Here each has its own.
- **Frames in 16 bits.** IRAF interpolates them into 16 bits again: the fractions
  go, and the pixels a frame does not reach turn into zeros that are averaged in.
  Here they are in real, and left out.
- The mask `--masktype` uses by default is the DQ, which IRAF has not.
- The log names each frame's own mask, and not the temporary one; it says which
  `statsec` was used, where IRAF prints the date; and it leaves out a threshold
  that IRAF sets for itself.
- There is no `headers`, `project` or `outtype`: the output is in real.
