Rotates images by any angle.

```console
$ harwood rotate m92.fits turned.fits 30
$ harwood rotate m92.fits whole.fits 33 --ncols 0 --nlines 0 --boundary constant
```

The angle is in degrees, counterclockwise when positive. The image turns about
its centre. `--xin` and `--yin` choose another point of the input, and `--xout`
and `--yout` where it goes in the output.

The output has the input's size, so the corners are cut. `--ncols 0 --nlines 0`
make it large enough for the whole image. What comes from outside the input is
filled as `--boundary` says: `nearest` repeats the edge, which draws streaks, and
`constant` writes `--constant`.

For a turn of 90 degrees or a flip there is no need to interpolate: use
[imtranspose](task:imtranspose) with a section, as in `"m92.fits[-*,*]"`.

The world coordinates turn with the image. Interpolation mixes neighbouring
pixels, so the noise looks smaller than it is, and the output has no variance or
flags; harwood says so when the input has them.

This is [geotran](task:geotran) with no database, as in IRAF.
[imlintran](task:imlintran) also changes the scale. Integers are written as
`real`; `--pixtype ""` cuts them to the input's type, as IRAF does. The pixels and
the world system are those of IRAF 2.18, bit for bit, on test images, on M92 and
on a Skinakas frame.
