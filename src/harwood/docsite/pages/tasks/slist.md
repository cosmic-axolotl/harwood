Lists the apertures of spectra, one line each, as IRAF's slist prints them.

```console
$ harwood slist in,pix
in 1 1 1 0 4010. 1.599999 120 first
in 2 2 2 1 4000.368 1.893651 120 second
in 3 3 5 0 4030. 1.800002 120 M 31
pix 1 4 4 -1 1. 1. 120 arc
$ harwood slist in --long-header --apertures 1
in: M 31
    EXPTIME = 1200.00  UT = 3:12:45.5      ST = 1:40:12.3
    RA = 0:42:44.30    DEC = 41:16:09.0    HA = -0:58:10.20    AIRMASS = 1.084
    1 1 1 0 4010. 1.599999 120 first
```

It lists harwood's own spectra and the images IRAF and others write: an
onedspec, a multispec, a long slit (each line across the dispersion is one
spectrum, and its aperture number is its line) and a cube (its first band). An
extension or a section works as in IRAF, and the wavelengths follow it:

```console
$ harwood slist ms.fits
ms.fits 1 1 1 0 6400. 1.25 400 first
ms.fits 2 2 1 1 6380. 1.267004 400 three apertures
ms.fits 3 3 1 2 6401.3 1.250627 400 third
$ harwood slist "slit.fits[*,101:200]" --apertures 1-2
slit.fits[*,101:200] 1 1 0 0 6525. 1.25 100 slit
slit.fits[*,101:200] 2 2 0 0 6525. 1.25 100 slit
```

A 2-D image says which axis is its dispersion with `DISPAXIS`; for one that does
not, `--dispaxis` does (onedspec's own parameter in IRAF).

After the name come the aperture's line in the file, its aperture and beam
numbers, its dispersion type (IRAF's DC-FLAG: -1 still in pixels, 0 linear, 1
linear in log10, 2 anything else, read off the wavelength column), the first
wavelength and the mean step to the last, the number of pixels, and the title:
the aperture's own, else the spectrum's. The first wavelength and the step are
computed in real, as IRAF's shdr computes them, so a step of 1.6 can say
1.599999. `--long-header` puts the exposure time, UT, sidereal time, RA, DEC,
hour angle and airmass of each spectrum first; `--apertures 1,3` lists some.

Four sessions IRAF 2.18 ran -- linear, logarithmic and pixel apertures, a beam
not its aperture's, titles and none, the long header, some apertures, and an
image that does not exist -- print the same, line for line. The beam is the
aperture's own number unless the spectrum says otherwise (`APBEAM` in its
header), as apall writes it.

Twenty-seven more, on onedspec, multispec, long-slit and cube images with their
sections and extensions, print the same too. Two things differ: a file whose
first extension holds the image opens without naming it, where IRAF asks for the
number, and IRAF's old multispec format (`APFORMAT` in the header) is not read:
harwood says so and goes on to the next.
