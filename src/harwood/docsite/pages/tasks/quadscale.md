Multiplies, or divides, the part of each amplifier by its own factor. With the gains it takes
the image from ADU to electrons, and the steps between the parts go away:

```console
$ harwood gainmeasure flat1.fits flat2.fits zero1.fits zero2.fits '[20:200,20:200]'
$ harwood quadscale obj_ot.fits obj_e.fits --gain11 1.05 --gain12 1.39 --gain21 1.74 \
    --gain22 2.46
```

`11` is the lower left amplifier, `12` the lower right, `21` the upper left and `22` the upper
right. The factors are 1 unless given. Take the bias out first, with [quadproc](task:quadproc):
the bias is not light, and multiplying it makes new steps.

The output is real. An uncertainty is multiplied by the square of the factor.

## Against IRAF

The same pixels where IRAF's works, which is for one amplifier and for two side by side. With four
it goes past the end of the image and dies ("segmentation violation"), leaving a broken file. With two
one over the other it gives the upper one `gain12`; here it is `21` by name and gets `gain21`.

The parameter `opperation` is spelt as IRAF spells it.
