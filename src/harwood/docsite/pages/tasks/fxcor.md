Measures the radial velocity of each object spectrum against one or more
templates of known velocity by Fourier cross-correlation, as IRAF's `fxcor`
does in batch (`interactive=no`). Each spectrum goes onto a log-wavelength
axis, and the one with the coarser step is rebinned onto the other's
(`--rebin`). The continuum is fitted and subtracted (`--continuum`, the `c_*`
parameters, IRAF's continpars), and the ends are tapered (`--apodize`). The
correlation peak is fitted inside a window, and its centre gives the
velocity.

```console
$ harwood fxcor obj1.fits obj2.fits tmpl.fits --output fx
```

The last name is the template; several templates go together, separated by
commas (`tmpl.fits,tmpl100.fits`), and every object is correlated with each.
This appends a line for each correlation to `fx.txt` and, with the default
`--verbose long`, a description of each fit to `fx.log`. `--output STDOUT`
prints the table instead.

The template's `VHELIO` is its known velocity. The observed and heliocentric
velocities need both headers' `DATE-OBS`, `UT` (or `UTMIDDLE`), `EXPTIME`,
`RA`, `DEC` and `EPOCH`, and the observatory (the image's `OBSERVAT` or
`--observatory`). Without them the table has the relative velocity only, and
the log's comments say what was missing. `--keywpars 'ut=UTSTART
exptime=ITIME'` names other keywords. `--imupdate` writes `HJD`, `MJD-OBS`,
`VOBS` and `VHELIO` into the object's header.

The fit is a Gaussian by default (`--function`, also `lorentzian`,
`parabola`, `center1d`). It takes the points above `--height` (a fraction of
the peak with `--peak`), between `--minwidth` and `--maxwidth`. The error is
Tonry & Davis', from the correlation's antisymmetric part, and the table
gives their R. `--window` and `--wincenter` (km/s) say where the peak is
looked for. `--osample` and `--rsample` limit the regions correlated, and
`--filter` with the `f_*` parameters (IRAF's filtpars) filters the
transforms.

The table, the log and the header values are IRAF 2.18's, character for
character, on 40 cases. That includes IRAF's habits:

- A header that lacks a keyword keeps what the previous spectrum left: its
  epoch, its date, its exposure time, its observatory. When the object's
  header fails, the table repeats the previous VHELIO and HJD.
- A `UTMIDDLE` with no date makes IRAF move the date a day on.

The Lorentzian makes IRAF 2.18's fxcor crash: its double-precision fit has
no Lorentzian. harwood fits it by the single-precision branch the code
keeps. Not ported: the interactive mode, the `.gki` plots, and the sinc and
deblend fits.
