IRAF's `pconvert`: a text catalogue as a table, with the same columns, types and units
and the parameters in the header.

```console
$ harwood pconvert obj001.mag obj001.fits
$ harwood pconvert obj001.mag bright.ecsv id,xcenter,ycenter,mag --expr "mag[1] < 18"
$ harwood pconvert obj002.mag obj001.fits --append
```

The table is FITS, or ECSV, which is text; astropy, TOPCAT and the `tb` tasks read
both. A quantity with several apertures is one column for each: `MAG[1]`, `MAG[2]`.
