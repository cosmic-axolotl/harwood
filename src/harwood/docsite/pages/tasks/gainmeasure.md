The gain and the read noise of each amplifier, from two flats and two zeros. It is
[findgain](task:findgain) done for all of them at once:

```console
$ harwood gainmeasure flat1.fits flat2.fits zero1.fits zero2.fits '[20:200,20:200]'
```

The section is a place in the part of the first amplifier. The same place of the others is used,
as far from the corner where each one reads. Without it all of the data are used.

- The four images must be raw, and the two flats of the same light, with thousands of counts and
  far from saturation.
- Choose a part evenly lit and with no bad columns. Nothing is clipped: one cosmic ray in it raises
  the noise.
- Do it with several pairs of images. How much the answers differ is their error.

`--no-print-headers` writes the numbers alone, for a script. The gains are what
[quadscale](task:quadscale) takes.

## Against IRAF

The same numbers to the last digit in the same pixels. In a header with sections for each amplifier
IRAF's pixels are displaced, as told in [quadsections](task:quadsections), so the numbers differ
by what the noise differs from one place to the next.

When the flats' difference is no noisier than the zeros', both write `INDEF`, and here a warning
says why.
