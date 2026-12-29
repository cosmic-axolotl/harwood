Subtracts the sky from fibre spectra, using the fibres that were on empty sky.

```console
$ harwood skysub field.ms.fits --output field_s.ms.fits --skybeams 0
$ harwood skysub field.ms.fits --output field_s.ms.fits --skyaps 2,5,8 --skyedit
```

The input is a file of spectra from [apall](task:apall), one for each fibre, with
the fibres' [response](task:msresp1d) divided out and the wavelengths in: the sky is
the same in all of them only then. The spectra of the sky fibres are combined into
one, and it is taken off every spectrum, resampled onto its wavelengths.

Say which fibres are on the sky by aperture, `--skyaps`, by beam, `--skybeams`, or
both. [slist](task:slist) shows the numbers. The sky fibres are in the output too,
unless `--objaps` or `--objbeams` leaves them out: what is left in them is a measure
of how well the subtraction went.

**A star in a sky fibre** spoils the sky. `--reject avsigclip`, the default, leaves
out what stands out at each wavelength, and needs three fibres or more. `--skyedit`
shows the sky spectra together in [specplot](task:specplot): `d` takes away the one
nearest the cursor, and `q` goes on with those left.

The sky is kept in `sky<output>`; `--no-saveskys` does not keep it. The error of a
spectrum is copied: the sky's own noise is not added to it, and with few sky fibres it
is not small.

## With IRAF

The pixels are IRAF 2.18's, to the last bit, and so is the log. What differs:

- **IRAF can empty your spectra.** When no spectrum matches the sky apertures, it goes
  on, and the output is left with no pixels; without an `output`, that is the input
  itself. Here nothing is written.
- With fewer outputs than inputs, IRAF writes the rest over their inputs. Here it is
  an error.
- The background band gains the sky that was taken off. IRAF subtracts it there too.
- `--skyedit` is off unless asked for, and does not ask for the rejection again.
