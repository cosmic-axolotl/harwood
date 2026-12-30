IRAF's `mk2dspec`: one-dimensional spectra spread over a frame, as a slit or fibres put them on
the detector, with the dispersion down the columns. The pixels are IRAF's.

```console
$ harwood mk1dspec star.fits --nlines 30
$ harwood mk1dspec sky.fits --nlines 20 --peak 1 --gfwhm 12 --temperature 5800
$ harwood mk2dspec slit.fits models.txt
  images: 1
  spectra: 2
  -> slit.fits
```

Each line of the models file is a spectrum:

```
star.fits   1 gauss  3 0 50 .002
sky.fits   10 slit  90 0 50 0
```

its image, what multiplies it, its profile across the slit (`gaussian` or `slit`, which has a
flat top), its width at half maximum in pixels and how much that grows a line, and its column
at the middle line and how much that moves a line. A line without all seven is passed over.
The spectrum's first pixel is the frame's first line, whatever its wavelengths.

A frame that exists is added to. Of an image of several spectra the first is used; a section,
`stars.fits[*,3]`, names another. Make the spectra with [mk1dspec](task:mk1dspec), and add the
noise with [mknoise](task:mknoise).
