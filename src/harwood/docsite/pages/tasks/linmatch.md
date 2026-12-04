IRAF's `linmatch`, ported (the batch mode): the linear transformation

    reference = bscale * input + bzero

that brings an input image to the intensity scale of a reference, measured
from the two images and written to a database. With `--output`, the inputs
are also scaled by it. It is the step before subtracting or combining frames
taken through different transparency, airmass or sky.

```console
$ harwood linmatch in1.fits,in2.fits ref.fits "grid 3 3" scale.db --output s1.fits,s2.fits
Average scale factors from in1.fits to ref.fits are 1.252697 -44.52372
	Scaling image in1.fits to image s1.fits ...
Average scale factors from in2.fits to ref.fits are 0.7695838 15.21373
	Scaling image in2.fits to image s2.fits ...
$ harwood linmatch in1.fits,in2.fits "" "" scale.db --scaling file
Average scale factors from in1.fits to reference are 1.252697 -44.52372
Average scale factors from in2.fits to reference are 0.7695838 15.21373
```

The numbers, the database and the scaled images are IRAF's, digit for digit.

- **Where the numbers come from** (`--scaling`, two words: bscale's
  algorithm, then bzero's):
  - `mean`, `median`, `mode` (the default is `mean mean`): each region gives
    a ratio of the statistic in the two images. A straight line, fitted
    through the regions' statistics with their errors in both coordinates,
    then gives bscale and bzero together.
  - `fit`: a straight line through the pixels of each region, the reference's
    against the input's, with errors from `--gain` and `--readnoise`.
  - `photometry`: `REFERENCE` and `REGIONS` are then photometry files of the
    same objects, one line each of `sky skyerr mag magerr`. The magnitude
    difference gives bscale, and the skies give bzero.
  - Numbers, such as `"1.2 30"`: taken as they are. With a number for bscale,
    bzero may still be measured (`"1.2 mean"`, `"1 fit"`).
  - `file`: read back from the database `LINTRANSFORM` (one record per input,
    or per `--records`). `REFERENCE` and `REGIONS` are then not read.
- **Regions** (`REGIONS`), in the reference image:
  - sections, steps allowed: `"[10:40,10:40] [60:110:2,60:110]"`;
  - `"grid nx ny"`, the image cut into nx by ny boxes;
  - centres, each followed by a comma: `"30 30, 90 30,"`, with boxes of
    `--dnx` by `--dny`;
  - a file of sections, or else of `x y` centres, one file per reference.
  The input is cut at the same place, moved by `--xshift`/`--yshift` or by a
  line of `--shifts`. A region that falls off either image is reported and
  left out.
- **Errors and rejection**: each region's pair counts with weight
  1/error². Regions whose pair is more than `--loreject`/`--hireject` sigma
  from the average are rejected `--nreject` times. In `fit`, pixels are
  rejected the same way, and pixels outside `--datamin`/`--datamax` are left
  out. For the statistics, a region holding such a pixel is left out instead.
  `--gain` and `--readnoise` take the reference's and the input's values,
  or a header keyword read from each image.
- **Database**: with `--databasefmt` (the default), one IRAF record per
  input, listing every region with its own pair. Without it, one line
  `image bscale bzero bserr bzerr`. An existing database is appended to, or
  refused with `--no-append`.

The cursor mode (`interactive=yes`) is not ported.

**IRAF quirks kept** on purpose, because the numbers depend on them:

- bzero's algorithm is used only when bscale is a number. `"mean median"`
  measures both with the mean.
- A single good region reports the bscale error as the bzero error too.
- The shift is cut to a whole pixel, toward zero, before the input region is
  taken.
- An input photometry file shorter than the reference's is not an error: the
  objects missing from it are dropped.
