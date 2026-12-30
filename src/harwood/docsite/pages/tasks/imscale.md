Multiply an image by the number that gives it the mean you ask for. A flat with a mean of 1 is the
usual reason.

```example
title: A frame with a mean of 1
run: harwood imscale red/obj001.fits n1.fits --mean 1 --verbose --lower 0 --upper 2000
after: reduced
output: |
  red/obj001.fits:  Mean = 320.2478
      Scale = 0.003122582
```

`--lower` and `--upper` say which pixels the mean is of; all of them are scaled. Without the
limits a few bright stars, or a bad column, set the scale.

The variance is scaled too, by the square. The output is real, whatever the input was.

## Against IRAF

IRAF adds the pixels in single precision. In a large image the sum loses digits, and the mean with
them: for 3000 x 3000 pixels of 1000.1 it is off by more than 1. Here the sum is in double, and in
a small image the last digit can differ. With no pixel between the limits IRAF writes an image
of zeros; here it is refused.
