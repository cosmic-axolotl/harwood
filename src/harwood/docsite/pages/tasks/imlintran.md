Rotates, scales and shifts images in a single interpolation.

```console
$ harwood imlintran m92.fits out.fits 10 10 0.5 0.5
$ harwood imlintran m92.fits flipped.fits 0 180 1 1
```

The four numbers are the rotation of the x axis and of the y axis, in degrees and
counterclockwise, and the scales in x and y.

The scales are input pixels per output pixel: 0.5 enlarges twice, 2 reduces to
half. It is the opposite of [magnify](task:magnify).

The same angle twice is a plain rotation. A y angle 180 degrees from the x angle
turns the image over, and other differences skew it.

`--xin`, `--yin`, `--xout` and `--yout` say which point of the input goes where;
left out, centre goes to centre. The output has the input's size, whatever the
scale; `--ncols 0 --nlines 0` fit the whole image.

`--fluxconserve`, the default, keeps the counts of a star when the scale
changes; without it, the level of the sky is kept.

Doing it all at once matters: each interpolation smooths the image a little, so
one that does everything is better than three in a row. The output has no
variance or flags; harwood says so when the input has them.

This is [geotran](task:geotran) with no database, as in IRAF. When the
transformation comes from matched stars, use [geomap](task:geomap) and geotran.
Integers are written as `real`; `--pixtype ""` cuts them as IRAF does. The pixels
and the world system are those of IRAF 2.18, bit for bit, on test images, on M92
and on a Skinakas frame.
