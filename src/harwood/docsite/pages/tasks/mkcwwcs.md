Like [mkcwcs](task:mkcwcs), but for a cube with a third, linear axis: the
celestial WCS of the first two axes plus the third axis' reference pixel,
value and increment -- a wavelength -- as IRAF's `mkcwwcs`. The RA is in hours.

```console
$ harwood mkcwwcs cube.fits --ra 10.008333 --dec 2.3333 --scale 0.5 --wpix 1 --wave 4000 --wscale 2
```
