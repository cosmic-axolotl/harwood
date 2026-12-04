IRAF's `psfmatch`, ported (the batch mode): frames taken in different seeing
brought to the same point spread function, so they can be subtracted or
compared pixel by pixel. The kernel that turns the input's psf into the
reference's is the ratio of their Fourier transforms; it is filtered where
the input carries no signal, and the input is convolved with it.

```console
$ cat objs.txt
30 32
93 28
61 65
$ harwood psfmatch in1.fits,in2.fits ref.fits objs.txt --output m1.fits,m2.fits
Completed computing/reading kernel kerin1.fits for image in1.fits
	Computing matched image m1.fits ...
Completed computing/reading kernel kerin2.fits for image in2.fits
	Computing matched image m2.fits ...
```

The kernels and the matched images are IRAF's, pixel for pixel. The
reference must be the sharper frame: a kernel can broaden a psf, not narrow
it.

- **Where the kernel comes from** (`--convolution`):
  - `image` (the default): from objects in both images. `PSFDATA` is a file of
    `x y` positions in the reference (one file per reference image), or a
    single `"x y"`. Each object is centred (`--center`), and a data region of
    `--dnx` by `--dny` is cut around it. The background is fitted outside the
    central `--pnx` by `--pny` (`--background none|mean|median|plane`, with
    `--loreject`/`--hireject`) and subtracted. The region is then tapered
    (`--apodize`), weighted by its flux and summed.
  - `psf`: from psf images. `REFERENCE` is the reference's psf and `PSFDATA`
    the inputs' psfs, one per input, all the same size.
  - `kernel`: read from the `--kernel` images and applied.
- **Filter** (`--filter`): the ratio is noise wherever the input's transform
  is small.
  - `replace` (the default) puts a Gaussian there, fitted to the rest, below
    `--threshold` of the peak.
  - `model` uses the Gaussian everywhere.
  - `cosbell` tapers the frequencies between `--sx1`/`--sx2` and
    `--sy1`/`--sy2`, made circular with `--radsym`.
  - `none` leaves the ratio as it is.
- **Flux**: `--fluxratio` (reference over input) is read from the
  transforms' zero frequency when left empty. The kernel is normalized to
  sum to `--normfactor`, or left as it is when that is empty.
- **Output**: one kernel per input. `--kernel` names it; empty, it is `ker`
  plus the input's name, written in the current directory. `--output` holds
  the convolved images, which use `--boundary`/`--constant` beyond the edges.

Even sizes are made odd, as in IRAF. The cursor mode (`interactive=yes`) is
not ported. On spectra, `background=plane` stops with IRAF's
`GSINIT: ymax <= ymin.`

Where harwood departs from IRAF:

- **Blank and comment lines** in the objects file are skipped. IRAF reads
  them as the last number its process parsed, even one parsed in an earlier
  run, and so may count a star twice or not at all.
- **The kernel image is always written.** With `verbose=no`, IRAF leaves an
  empty kernel image behind.
- **IRAF quirks kept** on purpose, because the numbers depend on them:
  - two numbers given as the background fit a median, as in IRAF;
  - an object whose centring box falls off the image empties the whole list.
