How many pixels have each bit at 0 and at 1. It tells whether the analogue to digital converter of
the camera works: a good one gives its low bits as many zeros as ones.

```example
title: The bits of a flat
run: harwood bitcount flat001.fits
output: |
  flat001.fits[120,100][short], npix=12000:
    bit     0's       1's     %0's    %1's
     0      6038      5962    50.3    49.7
     1      6020      5980    50.2    49.8
```

A bit that is always 0, or always 1, is stuck, and a warning says which. The high ones are not
always half and half, and need not be: they tell the level of the image, and not its noise.

Give it a **raw** image with some light in it. A processed one has real pixels, which have no bits
to count, and is refused; one that was multiplied and made integer again has bits that say nothing.
A bias has too little noise to fill more than the first few.

`--grandtotal` makes one count of all the images. They must be of the same type.

## Against IRAF

IRAF's counts 64 bits in images that have 32, and the percentages of a cube are those of its first
plane. Here the bits are the ones the image has, and the percentages are of all of it.
