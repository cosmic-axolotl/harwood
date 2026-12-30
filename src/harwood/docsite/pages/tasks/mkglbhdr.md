The cards that a list of images have in common, in an image with no pixels. What is left describes
the night or the instrument, and not one exposure.

```example
title: What three exposures share
run: harwood mkglbhdr red/obj001.fits,red/obj002.fits,red/obj003.fits common.fits
after: reduced
output: |
  cards: 28
  compared: 31
```

A card stays if every image has it exactly the same, with its value and its comment. The order is
that of the first image, or of `--reference`. `--exclude` leaves out keywords, with commas.

It is also a quick way to see if the images of a list go together: if `FILTER` is not in the
result, there are two filters in the list. See it with [imheader](task:imheader).

## Against IRAF

The same cards. IRAF leaves blank ones where it took cards out.
