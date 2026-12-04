IRAF's `xregister`, ported (the batch mode): the shift between frames is
measured from the frames themselves. Each reference region is
cross-correlated with the same region of the input over a window of lags
(`--xwindow` by `--ywindow`), the peak of the correlation is centred, and
the shifts of the regions are averaged. There are no stars to find and no
coordinates to match, so it works on crowded fields, extended objects and
spectra alike.

```console
$ harwood xregister in1.fits,in2.fits ref.fits "[20:108,20:108]" shifts.db --output a1.fits,a2.fits
Average shift from in1.fits to ref.fits is -2.343631 1.540486 pixels
	Shifting image in1.fits to image a1.fits ...
Average shift from in2.fits to ref.fits is 3.600539 -4.28669 pixels
	Shifting image in2.fits to image a2.fits ...
Overlap region: [5:125,3:123]
```

The shifts, the shifts file and the shifted images are IRAF's, number for
number and pixel for pixel. The shift is the one that moves the input onto
the reference.

- **Regions**: sections (`"[20:60,20:60] [70:110,30:100]"`), `grid nx ny`, or
  a file of sections, one file per reference image. A region larger than the
  frame is cut to it; one that is too small for the window, or falls off the
  input, is skipped with a warning and left out of the average.
- **Correlation**: `discrete` (the normalized cross-correlation, lag by lag),
  `fourier` (the same through the FFT, faster for big windows), `difference`
  (summed absolute differences), or `file`, which reads the shifts back from
  `SHIFTS` (a database record per image, or `image xshift yshift` lines with
  `--no-databasefmt`) and only applies them.
- **Peak**: `centroid` of the marginals within `--xcbox` by `--ycbox`,
  `parabola` through the three pixels around the maximum, `sawtooth`, or
  `none` (the maximum pixel).
- **Before correlating**: `--background mean|median|plane` (over the region,
  or its `--border`, with one `--loreject`/`--hireject` pass), `--apodize`
  (a cosine bell over that fraction of each end), `--filter laplace`.
- **Initial shifts**: `--xlag`/`--ylag` for the first image, `--dxlag`/`--dylag`
  from one to the next (empty: the shift just measured), or `--coords` files
  of reference points, which give each region its own starting lag.
- **Output**: `--output` shifts each input like [imshift](task:imshift)
  (`--interp-type`, `--boundary-type`), its WCS moved with the pixels. The
  overlap is the part of the reference every input still covers.

Windows and boxes are made odd, as in IRAF. The cursor mode
(`interactive=yes`) is not ported. A `plane` background needs regions of more
than one line: on spectra IRAF stops with `GSINIT: ymax <= ymin.`, and harwood
stops with the same message and suggests mean or median instead.

IRAF's quirks are kept, because the numbers depend on them: three reference
points are read but only two used; the border plane takes the right-hand
rejected points out at the left-hand x; and a shift counts as a whole pixel
only when the y shift equals the integer part of the x shift.
