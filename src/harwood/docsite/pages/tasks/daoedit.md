IRAF's `daoedit`, ported in its cursor-file form: at each star the cursor
names it measures the radial profile and prints what the photometry
parameters should be, and with colon commands it shows and sets them.

```console
$ harwood daoedit m92010.fits stars.cur

# XCENTER YCENTER       SKY SKYSIGMA    FWHM   COUNTS     MAG
   192.12   82.95      44.7     8.39    2.87  74258.5 -12.177
    63.67   19.12      43.8     7.55    2.99  56796.1 -11.886
fwhmpsf = 2.5
```

The file has IRAF's cursor lines: `192.1 82.9 1 a` measures the star near
that position, `:fwhmpsf` shows a parameter and `:fwhmpsf 2.9` sets it,
`:lpar datapars` lists a pset and `:unlearn daopars` resets one, `q` stops.
What is set goes into `harwood.yaml`, where [daofind](task:daofind),
[phot](task:phot) and the daophot tasks read it.

Each line is IRAF's measurement, figure for figure: the marginal centroid
in a box of `cbox`, the profile out to `annulus + dannulus + 1`, the sky as
the median of the annulus clipped once at 3 sigma, the FWHM where the
binned profile falls to half its peak, and the counts within the largest
aperture. A few bright, isolated stars give `fwhmpsf`; the sky sigma gives
datapars' `sigma`.

The keys that only draw (`r`, `i`) say so: to look at a profile, use
[imexamine](task:imexamine) `r`. A cursor off the image, where IRAF stops
with "Pixel subscript out of bounds", is skipped with a warning.
