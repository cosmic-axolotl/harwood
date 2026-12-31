The sky of an infrared night changes in minutes, and is brighter than what is under it. This takes
from each exposure the sky of the ones around it in time, where the stars were at other pixels.

```example
title: Three exposures, each less the sky of the other two
run: harwood rskysub red/obj001.fits,red/obj002.fits,red/obj003.fits s1.fits,s2.fits,s3.fits --ncombine 2 --nmin 2
after: reduced
output: |
  New scale factor is  1 / 286.8576
  Sky subtracting image red/obj001.fits and writing to s1.fits
```

It has two steps. First the level of each image: one over its median, after clipping, goes to
`SKYSCALE` in the header **of the input**. Then the sky: the `--ncombine` neighbours, each at that
level, are combined, brought to the level of the image, and subtracted. The image itself is never
in its own sky.

The images have to be in the order they were taken, and the telescope has to have moved between
them. If it did not, the stars are in the sky too, and subtract themselves.

## Keep the stars out

An average still has a trace of each star, over `--ncombine`. In order of effort:

| | |
|---|---|
| `--combine median` | a star in one exposure does not move the median |
| `--nhirej 1` | the average without the highest value at each pixel |
| `--omasks` | what the clipping threw out, stars above all, is masked, and does not enter the sky of the others |
| `--imasks` | masks of your own, as those of [objmasks](task:objmasks); `!BPM` takes the name from the header, and `^` turns them over. `--useimasks` uses them for the level too |

A pixel that is masked in every neighbour has no sky. It gets `--blank`, a warning says how many
there are, and `--hmasks` writes where: 0 is a hole.

## Do it again

`--no-rescale` takes the levels already in the headers, and `--no-resubtract` leaves the outputs that
exist. Together, they add the last exposures of the night to a list. With `''` for the output
only the levels are found.

`--scale` can be `none`, a `!KEYWORD`, or `@file` with a number for each image, when the median is
not a good level: a nebula that fills the field, for one.

[runmed](task:runmed) is the running median alone, with no masks of stars.

## Against IRAF

Without masks the pixels are the same. With masks, IRAF 2.18 has errors that are not repeated
here, and it was compared with its own source with the first three mended:

- the last line of the first image is left out of its level;
- when two exposures enter the average at once, the first is lost;
- `--omasks` with `^` in `--imasks` turns over the masks it has just written;
- one mask for all the images stops at the second one, with a median;
- a pixel with no sky is the image less `--blank`, where the help says it is `--blank`;
- in images of integers the image over its sky, some 1.0, is kept in integers, and the level is
  off. Here the output is real.

On a real night (OSIRIS at the SOAR, 27 exposures in J with the sky rising by a third) the levels and
the images are IRAF's, bit by bit.
