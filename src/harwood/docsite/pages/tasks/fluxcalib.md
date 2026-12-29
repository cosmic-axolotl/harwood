Turns the counts of long-slit frames into flux, with sensfunc's curve.

```console
$ harwood extinction ngc660.fits ngc660_ext.fits
$ harwood fluxcalib ngc660_ext.fits ngc660_flux.fits sens.fits
Flux calibration: ngc660_ext.fits --> ngc660_flux.fits.
```

The third name is the sensitivity spectrum [sensfunc](task:sensfunc) wrote, from a
standard star extracted and measured with [standard](task:standard). The counts are
divided by the sensitivity, the exposure time and the width of a pixel in
wavelength: the result is in erg/cm2/s/Angstrom, or in erg/cm2/s/Hz with `--fnu`.

**Correct the extinction first**, with [extinction](task:extinction): sensfunc's
curve is for light above the atmosphere. harwood says so when a frame was not.

The exposure time is EXPTIME, ITIME or OTIME, in seconds; `--exposure` names another
keyword. The curve need not have the steps of the frame, and is interpolated. It
does have to cover its wavelengths: beyond the curve a pixel gets the value of the
nearer end, and harwood says how many did.

The output has FLUXCOR, CA-FLAG at 0 and the unit in BUNIT.

## With IRAF

The pixels are IRAF 2.18's, to the last bit. What differs:

- **IRAF can delete your frame.** When the calibration fails -- no exposure time in
  the header is enough -- it deletes the output, and if that is the input's own
  name, the frame is gone. Here a frame that cannot be calibrated is left as it
  was, and named.
- A frame whose wavelengths fall along the axis comes out of IRAF with negative
  flux. Here it is positive.
- IRAF's `exposure` is `otime` unless you change it.
- IRAF writes the input's header again as it goes. Here the input is only read.
