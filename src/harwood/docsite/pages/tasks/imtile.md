Puts images side by side on a grid, in one image: the frames of a night to look at together,
or the pieces of a detector read one by one.

```example
title: Three frames and an empty place
run: harwood imtile red/obj001.fits,red/obj002.fits,red/obj003.fits tiles.fits 2 2 --missing-input 4
after: reduced
output: |
  imcopy  red/obj002.fits[*,*]  tiles.fits[102:201,1:100]  INDEF  0.
  imcopy  nullimage  tiles.fits[102:201,102:201]  INDEF  0.
```

The two numbers are how many images side by side, and how many rows of them. Their product is
the number of images, plus the places left empty with `--missing-input`. Each line printed is
an image: where it went, its median, and what was added to it.

| | |
|---|---|
| `--start-tile` | the corner of the first image: `ll`, `lr`, `ul` or `ur` |
| `--row-order` | the next one goes beside it; `--no-row-order`, above or below it |
| `--raster-order` | every other row goes backwards, as a telescope scans |
| `--ncoverlap`, `--nloverlap` | the columns and lines two neighbours share; -1 leaves one empty between them |
| `--trim-section` | the part of each image that is used |
| `--ovalue` | what goes where there is no image |

With `--median-section` the median of each image is measured, and `--subtract` takes it off:
images with different skies come to one level. `--median-section "[]"` is the whole image.

Where images overlap, one is on top of the other; they are not averaged. The images are not
resampled and the output has no world coordinates. To put a mosaic in register on the sky use
[wregister](task:wregister), and to look for the shifts in the overlaps
[irmosaic](task:irmosaic), which is this same grid with a database for
[iralign](task:iralign).

The lines and the pixels are IRAF 2.18's for the four corners and the four orders, with
overlaps, gaps and empty places. When `--nlines` asks for more lines than the grid has, IRAF
forgets to fill the last of them.
