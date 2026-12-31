The signal to noise of a spectrum before taking it, or the time it takes to get one: with this source,
telescope, slit, disperser and detector.

```example
title: Ten minutes on a star of 18, with 600 lines per mm
run: harwood sptime --disptype grating --gmm 600 --blaze 13 --wave 5500 --refflux 18 --time 600 --rdnoise 5 --graphics ""
output: |
  	Central dispersion = 15.7 Angstroms/mm, 0.313 Angstroms/pixel
  	Ruling = 600 lines/mm
  Exposure time: 600.00s (0:10:00.0)
```

With `--time` it gives the S/N. With `--sn` it gives the time that takes, divided so that no exposure is
longer than `--maxexp`. The S/N is of one pixel along the dispersion, at the central wavelength,
and the last lines have it for a resolution element.

## The source

`--refflux` is its magnitude or flux at `--refwave`, in `--funits`: `AB`, `F_lambda`, `F_nu` or a band,
as `V`. `--spectrum` is its shape: a `blackbody` of `--temperature`, a power law, or a table. `--E` reddens it.

Without a `--sky` there is none, and without an `--extinction` the atmosphere is perfect. For a faint
source both matter more than anything else.

## A spectrograph

Each part may have a table, a text file with the wavelength in Angstroms and the efficiency, or a single number:
`--telescope`, `--corrector`, `--filter`, `--disperser`, `--collimator`, `--camera`, `--detector`
and others. What is not given counts as perfect, so **what is left out makes the answer better
than the truth**.

The comments of a table can have parameters, and the one of `--spectrograph` can have them all:

```console
$ cat mine.dat
# title = "Our spectrograph"
# area = 20000
# scale = 25
# colfl = 0.5
# camfl = 0.2
# disptype = "grating"
# gmm = 600
# blaze = 13
# detector = "ccd.dat"
# pixsize = 0.0135
# rdnoise = 4
# gain = 1.5
3000 0.6
5000 0.8
9000 0.75
$ harwood sptime --spectrograph mine.dat --wave 6563 --width 1.5 --refflux 16 --funits V --sn 100
```

What is given in the command line comes first. `--specpars` reads the parameters IRAF's `eparam` saved.

The slit's `--width`, `--length` and `--diameter` are in arcseconds, or in pixels of the detector
when negative. The disperser is `grating`, `grism` or `generic`, this last with only its `--wavelength`
and `--dispersion`; a cross disperser has the same parameters with an `x`.

## Across the detector

`--output` makes graphs of any of the quantities by wavelength, separated by commas or `ALL`:
`counts`, `snr`, `thruput`, `disperser`... `--list` writes them as columns.

```console
$ harwood sptime --spectrograph mine.dat --wave 6563 --refflux 16 --time 900 --output counts,snr,thruput --list sn.txt
```

## Against a real spectrum

Two spectrophotometric standards, LTT 377 and LTT 1020, taken with FORS2 at the VLT on 2015 August
14 through a 5 arcsecond slit, with three grisms. Given the stars' tabulated fluxes, the header's
gain and exposure time, CTIO's extinction and the efficiency of telescope and spectrograph that ESO
publishes (the upper envelope of hundreds of nights), the counts foretold were 1% to 15% above
those measured from 4100 to 8900 Angstroms, most within 8%. Two things to know:

- Where the efficiency falls fast, the answer is only as good as the table. At 3700 Angstroms
  ESO's nights go from 2% to 5%, and the counts foretold were up to twice those measured.
- The S/N is that of the photons and the readout. For 275 a pixel foretold, a spectrum without its
  flat field gave 100 to 150, and one with the pixels' response taken out 150 to 240: over some
  100, it is the flat field that decides, and sptime does not know about it.

## Against IRAF

The numbers are IRAF's. Some are not to be trusted without a warning, and here they have it:

- **The error of the sky.** IRAF's counts it in one pixel, and the sky is taken out of all the pixels the source
  covers. The S/N shown is IRAF's, and when it matters a warning gives the one with all of it.
- A grating that cannot be, as one whose angles have no solution, is quietly taken there as one of 300
  lines per mm with a blaze of 6 degrees.
- A `generic` disperser is always centred on its own wavelength, whatever `--wave` says.
- A table that ends before the detector does is held at its last value.

IRAF's reads `diameter` only with a fibre, and always says that the S/N is limited by the aperture; its vignetting
is not in the cumulative column. The S/N does not change with any of these.
