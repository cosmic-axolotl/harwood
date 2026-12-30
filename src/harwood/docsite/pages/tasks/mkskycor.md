Makes an illumination correction from images of blank sky.

```console
$ harwood mkskycor blankV.fits --output IllumV.fits --flatcor --flat FlatV.fits
$ harwood ccdproc @obj.lis --flatcor --flat FlatV.fits --illumcor --illum IllumV.fits
```

A flat of the dome or of a screen is not lit as the sky is, and what it gets wrong stays in
every image as a slow slope, often of some per cent. A frame of blank sky, divided by that
flat, shows it. This task smooths such a frame, and [ccdproc](task:ccdproc) divides by it with
`--illumcor`.

The steps of ccdproc asked for (`--overscan`, `--trim`, `--zerocor`, `--darkcor`,
`--flatcor`) are done first, and those the header says are done are passed over. The frame has
to be divided by the flat: if it is not, a notice says so.

## The smoothing

Each pixel is the average of a box around it. The box is small at the edges, `--xboxmin` and
`--yboxmin`, and grows to `--xboxmax` and `--yboxmax` in the middle. Below 1 they are a
fraction of the image.

What stands out of the average by `--lowsigma` or `--highsigma` times the rms of its line is
left out: stars, in most cases. Bright ones leave a mark all the same. The best frame is the
median of several of the same field, moved between exposures, or of several fields: see
[combine](task:combine). Always look at the result: it must have no stars and no small
detail.

## Which of the five

| you have | and want | use |
|---|---|---|
| blank sky | a correction to give to `ccdproc --illumcor` | mkskycor |
| blank sky | one flat with everything in it | [mkskyflat](task:mkskyflat) |
| only the flat | a correction that takes the lamp out | [mkillumcor](task:mkillumcor) |
| only the flat | a flat without the lamp | [mkillumflat](task:mkillumflat) |
| blank sky with fringes | the fringes alone | [mkfringecor](task:mkfringecor) |

With blank sky, use it: the two that have only the flat suppose that the sky lights the
detector evenly.

## With IRAF

The pixels of IRAF 2.18, bit for bit, in the 24 sessions compared for the five tasks and on a
real flat, but for two errors of IRAF:

- **When the largest and the smallest box in y differ by an odd number, IRAF never takes the
  first line of the image out of the average.** It happens with the defaults in images of 512,
  1024 or 2048 lines. On a real flat of 1024 lines it changed the last lines by 0.7%, and the
  worst pixel by 7%. Here the largest box is one line larger; in IRAF, `yboxmax=257` in place
  of 0.25 gives the right result for 1024 lines.
- With a box as tall as the image, IRAF loses the lines it has read, and half of the result is
  wrong.
