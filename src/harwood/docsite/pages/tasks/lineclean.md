Fits a function to every line of an image and puts the fit where a point stood out
from it: cosmic rays on a spectrum, bad pixels on a smooth flat.

```console
$ harwood lineclean spec.fits clean.fits --order 10 --niterate 4
$ harwood lineclean flat.fits clean.fits --function legendre --order 5 --low-reject 0
$ harwood lineclean "frame.fits[5:40,3:30]" clean.fits
```

The fit is ICFIT's, as in [fit1d](task:fit1d): `--function`, `--order`, `--sample`,
`--naverage`, the limits `--low-reject` and `--high-reject` in sigmas (0 for none),
`--niterate` and `--grow`. Only the rejected points change; every other pixel is
the input's, in the input's pixel type.

It cannot tell a cosmic ray from an emission line: whatever the function does not
follow is replaced. Look at the lines first with `--interactive`, which asks which
to fit and opens each in the icfit window; what is set there cleans the image. On
an image with stars, [cosmicrays](task:cosmicrays) knows the difference.

A section cleans only that part, and the rest of the image is copied. With
`--naverage` the fit goes through the averages, and the points are then compared
with it one by one. An image may have any number of axes: each of its lines is
fitted.

Twelve sessions run in IRAF 2.18 give the same pixels, bit for bit.
