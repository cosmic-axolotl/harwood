Finds the stars of a celestial catalogue in an image, as IRAF's `ccfind`:
each catalogue position is projected into the image through its WCS
(`--usewcs`) or a plate solution given as parameters, and, with `--center`,
centred on the star by a marginal centroid in a box of `--cbox` pixels.

```console
$ harwood ccfind catalog.txt found.txt obj001.fits --usewcs --center
```

Stars that fall off the image, or that cannot be centred, are left out of the
output and reported. The output is pixel positions next to the catalogue
lines, which is what [ccmap](task:ccmap) fits. Every line is IRAF's.
