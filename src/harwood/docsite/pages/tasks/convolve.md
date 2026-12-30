Convolves images with a kernel of your own: each pixel becomes the sum of those around it, each
times its number in the kernel.

```example
title: A small smoothing, by numbers
run: harwood convolve red/obj001.fits out.fits ".0625 .125 .0625; .125 .25 .125; .0625 .125 .0625"
after: reduced
output: |
  3x3
  -> out.fits
```

Numbers are apart by blanks or commas, and `;` ends a row (`--row-delimiter` changes it). If they
add up to 1 the image keeps its level; harwood does not make them do so. `--plan` shows the size
and the sum.

## Which way is up

On the command line the first row is the lowest line, as in an image. In a file it is the
highest, so that the kernel is seen as it will be on the screen:

```console
$ cat up.ker
 1  1  1;
 0  0  0;
-1 -1 -1;
$ harwood convolve obj001.fits slope.fits up.ker
```

The kernel is laid over the image as it is, and not turned round as in the mathematical
convolution. For a symmetric kernel it is the same; for any other, turn it yourself if that is
what you want.

## Faster

A kernel that is a row times a column can be given as the two, and then lines are convolved with
one and columns with the other:

```example
title: The same, as a row and a column
run: harwood convolve red/obj001.fits out2.fits ".25 .5 .25" --ykernel ".25 .5 .25"
after: reduced
output: |
  -> out2.fits
```

`--radsym` says that the kernel is the same turned left to right and upside down, and reads half
of it. IRAF believes it of any kernel; harwood refuses one that is not.

An even side reaches one pixel further to the left, or below.

For a Gaussian see [gauss](task:gauss), for the mean of a box [boxcar](task:boxcar), and for
slopes and edges [gradient](task:gradient) and [laplace](task:laplace). The output has the
input's pixel type. The pixels are IRAF 2.18's.
