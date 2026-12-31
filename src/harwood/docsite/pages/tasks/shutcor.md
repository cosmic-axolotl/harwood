How late or early the shutter is. A shutter that opens for 1.03 s when it is asked for 1 matters
little in a long exposure, and makes the standard stars of 1 s wrong by 3%.

```console
$ harwood shutcor flat1s.fits,flat2s.fits,flat5s.fits,flat10s.fits,flat30s.fits --section "[100:900,100:900]"
```

Take flats of a lamp that does not change, from very short exposures to long ones, four or more.
Their level grows in a straight line with the time, and the line reaches zero light at minus the
correction. Add it to the exposure times in the headers, as with
[hedit](task:hedit), and the short ones are right.

The images must be without their overscan, or the bias would count as light, and not divided by a
flat that has the shutter's error too. It is told when they are not so. `--exposure` names the
keyword of the time.

## Against IRAF

IRAF's ignores `section`, and measures the whole image. And when one image has been divided by a
flat it says it of all. Here the section is used, and the images are named.
