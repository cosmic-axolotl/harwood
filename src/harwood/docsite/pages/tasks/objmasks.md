Finds what is not sky in an image and writes a mask of it: 0 is sky, and each
object has a number. The mask keeps stars out of a sky flat, a background or a
combination.

```console
$ harwood objmasks n1.fits n1mask.pl
$ harwood objmasks n1.fits n1mask.pl --skys n1sky.fits --sigmas n1sig.fits
$ harwood objmasks 'n*.fits' @masks.lis --omtype boolean
$ harwood objmasks n1.fits n1mask.pl --convolve 'gauss 7 7 1.5 1.5' --hsigma 2.5
```

It works in four steps:

1. **Sky.** A plane is fitted, and then the sky and its sigma are measured in
   blocks, ten across the shorter side of the image. With an object larger than a
   block, use fewer: `--blksize -3`.
2. **Detection.** Each pixel is averaged with its neighbours (`--convolve`), and
   the ones more than `--hsigma` above the sky are taken. Those that touch are one
   object, if there are `--minpix` of them and they are significant (`--sigavg`,
   `--sigmax`). `--ldetect` looks for dark ones too.
3. **Growing.** Up to `--ngrow` rings of pixels go around each object, until its
   area is `--agrow` times what it was.
4. **Writing.** The mask, and the maps of the sky if you name them.

**Look at the mask before you use it**, over the image. If most of the image is
masked, harwood says so: the sky was not found.

## The mask

| `--omtype` | bad pixels | objects |
|---|---|---|
| `numbers` | 1 to 10, or `--bpval` | 11 and up, one for each |
| `boolean` | 1 | 1 |
| `colors` | 1 | 2 to 9, to tell neighbours apart on the screen |
| `all` | as numbers | as numbers, plus 2^24 at an object's edge and 2^26 in a dark one |

A name without an extension becomes a pixel list, `.pl`, as in IRAF. One that ends
in `.fits` becomes an image. A file with several images gets a FITS file with a
mask for each, under the same names; `--extnames` chooses some of them.

Bad pixels come from the image's BPM keyword, from `--masks`, and from the DQ
extension of a file harwood reduced. A saturated star is still a star.

## The maps

`--skys` and `--sigmas` take a number, a map that exists, or a name to write. A
map that exists is **used**, not written again: remove it to measure anew. What is
written is small, a pixel for each block, with the keywords that say where it
falls on the image. Only maps to write are measured a second time, from the first
sky; objects still count then, as in IRAF, so in a crowded field they stay a
little high.

## With IRAF

The masks and the maps are IRAF 2.18's, pixel for pixel, in 47 sessions and on a
real image of M92. These things differ, because IRAF's result is wrong:

- With `bilinear`, `gauss` and most kernels that are not flat, IRAF detects the
  whole image as one object. For the ones it does not, its noise after the
  convolution is right only if all the weights are 1. Here three sigma are three
  sigma with any kernel.
- Next to a bad pixel fewer pixels are averaged, and the noise is larger. IRAF
  says it allows for that and does not: with many bad columns it makes almost
  twice as many false detections.
- A pixel two objects grow into goes to the brighter one, as its manual says.
- Two pieces that meet only by the corners of one pixel are one object.
- An image so narrow that its map has a single column loses its sky in IRAF, and
  one with fewer than about 100 lines stops it. Both work here.

IRAF's `objmasks` hides a second task, `objmasks1`, with the finer parameters.
Here they are options of this one. Its splitting of blended objects is not here;
nor are its catalogues, gains and reference images. For magnitudes use
[daofind](task:daofind) and [phot](task:phot). IRAF writes the mask's name in the
image, as OBJMASK; here `--record` does.
