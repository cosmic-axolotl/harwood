The cards that a list of images have in common, in an image with no pixels. What is left describes
the night or the instrument, and not one exposure.

```example
title: What three exposures share
run: harwood mkglbhdr obj001.fits,obj002.fits,obj003.fits common.fits
after: night
output: |
  cards: 15
  compared: 16
```

A card stays if every image has it exactly the same, with its value and its comment. The order is
that of the first image, or of `--reference`. `--exclude` leaves out keywords, with commas.

Reduced images carry the time each step was done, in `CCDPROC`, `HRWDDATE` and others. Two images
reduced in the same minute have it equal, and it would stay: `--exclude CCDPROC,HRWDDATE` leaves it out.

It is also a quick way to see if the images of a list go together: if `FILTER` is not in the
result, there are two filters in the list. See it with [imheader](task:imheader).

## Against IRAF

The same cards. IRAF leaves blank ones where it took cards out.
