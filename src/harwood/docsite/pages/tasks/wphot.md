[phot](task:phot) with weights: each pixel of an aperture counts by how much of
the star it should hold against its own noise. The rim of an aperture is nearly
all sky, and in phot it adds its noise as fully as the core adds its light;
here it hardly counts. It is worth most for faint stars.

```console
$ harwood wphot obj001.fits obj001.coo obj001.omag --weighting gauss --fwhmpsf 3.2 --epadu 2 --readnoise 5 --apertures 6
```

`--weighting` is the shape a star is taken to have:

| | |
|---|---|
| `constant` | every pixel the same: phot's own sums |
| `gauss` | a gaussian of `--fwhmpsf` |
| `cone` | a cone that falls to nothing `--fwhmpsf` from the centre |

The sum is then brought back to counts by the whole profile, so the magnitude
is the light a star of that shape would have. That is what to watch: the shape
is assumed, not measured. A `--fwhmpsf` that is not the image's shifts every
magnitude, by the same amount only while the seeing holds, so measure it first,
with [fitpsf](task:fitpsf) or [radprof](task:radprof), and use the same
weights for the standards. The gain matters too, since the photons are half of
the noise: with `--epadu` left at 1 the run says so.

Everything else is phot's -- the parameters, the table, the keys, with
`:weighting cone` among them, and `--format iraf` for IRAF's `.omag` file. The
numbers are IRAF's to the last digit it prints: on test fields with bad pixels
and stars at the edge, on an M92 frame and on one of the Skinakas nights.

With `gauss` and `--datamin` or `--datamax`, IRAF lets pixels below zero into
the noise of the others. harwood keeps to that, so that the numbers agree.
