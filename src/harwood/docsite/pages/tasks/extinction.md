Corrects long-slit frames for the light the atmosphere took.

```console
$ harwood extinction ngc660.fits ngc660_ext.fits
Extinction correction: ngc660.fits -> ngc660_ext.fits.
$ harwood extinction @obs.lis @ext.lis --extinction 'onedstds$ctioextinct.dat'
```

The frame has to have its wavelengths, from [transform](task:transform). Each pixel
is multiplied by `10^(0.4 x airmass x extinction)`, the extinction read from the
site's curve at the pixel's wavelength. For an extracted spectrum use
[calibrate](task:calibrate), which does this and the flux together.

The airmass is the header's AIRMASS, or `--airmass`. Without either it is worked
out from ZD, or from HA (or ST and RA), DEC and LATITUDE, and written in the
output. [setairmass](task:setairmass) gives a better one, at the middle of the
exposure.

The output has EXTCOR, and EX-FLAG at 0, so that the correction is not made
twice: a frame that has them is left out and named. A variance is multiplied by
the square of the factor.

An extinction table has a limited range. Beyond it the curve is continued, as in
IRAF, and harwood warns: that part is a guess.

## With IRAF

The pixels are IRAF 2.18's, to the last bit. What differs:

- The output is always in real. IRAF writes a 16-bit frame back in 16 bits, with
  the fractions dropped.
- When a frame cannot be corrected, or already was, IRAF leaves an output of one
  pixel with the frame's header. Here nothing is written.
- In a cube with the dispersion along the columns, IRAF takes the factor of the
  last wavelength from outside its table, and that line comes out as zeros. Here
  it is right.
- `--dispaxis` stands for the package's `longslit.dispaxis`.
