Combines exposures of one field and leaves the cosmic rays out. It is
[imcombine](task:imcombine) with other defaults, and takes all its parameters:

| | |
|---|---|
| `--combine` | average |
| `--reject` | crreject: only what is too high, against the detector's noise |
| `--scale` | mode: the sky of each image is brought to the first's |
| `--hsigma` | 3 |

```example
title: Three exposures, their gain and read noise from the header
run: harwood crcombine red/obj001.fits red/obj002.fits red/obj003.fits stack.fits --gain GAIN --rdnoise RDNOISE
after: reduced
output: |
  images: 3
  -> stack.fits
```

This is the best way there is to take cosmic rays out: nothing is guessed from the pixels
around, since another exposure has the true value. With one image only, use
[cosmicrays](task:cosmicrays) or [craverage](task:craverage).

crreject needs `--gain` and `--rdnoise`, as numbers or as the keywords that have them. IRAF
goes on without them, with 1 and 0, and rejects good pixels; here it asks.

The images must be in register: a star that moved by a pixel between them is high in one and
low in the others, and loses its core. [imalign](task:imalign) puts them in place.

`--scale mode` multiplies. If what changes between the exposures is the sky, added and not
multiplied, use `--scale none --zero mode`; if it is the exposure time, `--scale exposure`.

Checked against IRAF 2.18's crcombine, by average and by median.
