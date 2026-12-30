The sky of a night, image by image. For each image of a list it takes the ones before and after
it, and writes the median of them all at each pixel. If the telescope moved between the
exposures, each pixel saw a star once and sky the other times, and the median is the sky.

```example
title: Each frame less the median of the three around it
run: harwood runmed red/obj001.fits,red/obj002.fits,red/obj003.fits d1.fits,d2.fits,d3.fits 3 --scale mode --outtype difference
after: reduced
output: |
  scale = 1.
  -> d1.fits
```

`WINDOW` is how many images, 3 or more. An odd number has the image in the middle. At the
beginning and the end of the list the window stops at the first or the last image. The images
have to be in the order they were taken.

It is made for the infrared, where the sky changes in minutes; five to nine images are usual.

| | |
|---|---|
| `--outtype` | `filter`, the sky; `difference`, the image less it; `ratio`, the image over it |
| `--exclude` | leave the image out of its own sky. Do it for a difference: otherwise many pixels are their own median, and come out as exactly 0 |
| `--scale` | bring the images to one level first: `mode`, `!KEYWORD` or `@file` |
| `--outscale` | leave the output at that level, and not at its image's |
| `--nclip` | leave out values over median + nclip x (median - lowest): stars, when the images are few |
| `--navg` | average that many of the middle values, less noisy than one |

With `--inmaskkey BPM` the pixels not 0 in the mask each image names in that keyword are left
out. `--masks` writes how many values were averaged at each pixel, and 0 is where none were left
and `--blank` was written.

## Against IRAF

IRAF 2.18's runmed does not run in a 64-bit computer: it stops with a segmentation violation, for
two pointers converted twice. The pixels here were checked against its own source with those
mended, and are the same but for four things:

- `--navg` is ignored by IRAF in the images far from the ends of the list, unless a mask or
  `--exclude` is used. Here it is used in all;
- `--nclip`, where the median is also the lowest value, takes every value out in IRAF. Here
  the ones equal to it stay;
- `--storetype short` moves negative values up by one at every image read. Here they are
  rounded;
- the mode of an image with no pixel over its median + 2 sigma is, in IRAF, whatever was in
  memory. Here it is found.
