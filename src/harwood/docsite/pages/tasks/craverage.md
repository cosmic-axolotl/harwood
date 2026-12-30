Finds cosmic rays without taking the stars for them. Each pixel is compared with the average of
the box around it, the pixel itself left out; and that average, with the median of the pixels
around the box. In a star the whole box is bright, and nothing is looked for there.

```example
title: In a star field no star is touched
run: harwood craverage red/obj001.fits clean.fits --crmask found.fits --objval 2 --var0 6.25 --var1 0.5
after: reduced
output: |
  -> clean.fits
  -> found.fits
```

The mask has 1 at the cosmic rays and, with `--objval 2`, 2 at the objects: look at it over the
image to see what was protected. [crmedian](task:crmedian) takes 878 pixels of the same frame.

| | |
|---|---|
| `--navg` | the side of the box, 5 pixels |
| `--nbkg` | the width of the background around it |
| `--nrej` | the highest pixels left out of the average, for cosmic rays wider than one |
| `--hcrsig`, `--lcrsig` | sigmas over and under the average a pixel is hit from |
| `--hobjsig`, `--lobjsig` | sigmas of the average from the background an object begins at |

A cosmic ray on a star is not found. With `--hobjsig` and `--lobjsig` very large there are no
objects, and they are looked for everywhere.

The noise is a model, or measured in the image, as in [crmedian](task:crmedian).

## A mask from before

If the mask in `--crmask` exists, its pixels are left out of the averages, the backgrounds and
the sigmas, are not looked at again, and keep their values; what is found is added. So the
bad columns of a detector do not count, and the task can be run twice, for the cosmic rays that
hid beside others:

```console
$ harwood craverage obj001.fits "" --crmask hits.fits --var0 6.25 --var1 0.5
$ harwood craverage obj001.fits clean.fits --crmask hits.fits --var0 6.25 --var1 0.5
```

`!BPM` is the mask each image names in its BPM keyword; it is written over, so work on a copy.

`--crgrow` and `--objgrow` make what was found wider in the mask, and not in the image.

## Against IRAF

Pixels, averages, sigmas and masks are IRAF 2.18's, a real frame of M92 included, but for
these:

- of a mask that exists IRAF looks, for the background under the box, at one pixel for the
  whole line. Here it is each pixel's;
- in a mask that exists IRAF writes its first line, and loses the others. Here it is whole;
- of an image of integers IRAF writes integers; here the output is real, as an average is.

`--average` is, as in IRAF, the average minus the background, whatever its manual says. And
`--nrej` stops at half of `--navg`, rounded down, minus one: 1 in a box of 5. IRAF does it in
silence; here a warning says so.
