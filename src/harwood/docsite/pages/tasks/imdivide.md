Divides one image by another and brings the ratio to a level: the numerator's mean, a mean of
your own, or none.

```example
title: The ratio of two frames of the same field
run: harwood imdivide red/obj001.fits red/obj002.fits ratio.fits --rescale norescale --verbose
after: reduced
output: |
  Task imdivide:
```

```console
$ harwood imdivide obj.fits flat.fits objf.fits --verbose
Task imdivide:
    obj.fits: Mean = 477.6
    flat.fits: Mean = 482.1064
    objf.fits: Mean = 0.9109546
    objf.fits: Scale = 524.2852
```

| `--rescale` | the ratio's mean |
|---|---|
| `numerator` | the numerator's: an image divided by a flat keeps its counts |
| `mean` | the number in `--mean` |
| `norescale` | what it comes out |

The scale is one number for the whole image, from the mean of all its pixels. A bright star or
a few bad pixels move it. To flatten images, make the flat's own level 1 with
[normalize](task:normalize) and divide without a scale, or use [ccdproc](task:ccdproc): the
scale is then the same for every image of the night, and their counts can be compared.

Where the denominator is zero the output is `--constant`, the pixel is flagged as no data, and
a warning says how many there were. They count for the mean, as in IRAF.

The output is real, with the numerator's header; `--title` gives it another title. The
variances of the two images are propagated, and multiplied by the square of the scale. The
error of the scale itself is not in them.

Means, scales and pixels are IRAF 2.18's.
