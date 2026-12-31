Processes images of a chip read out by two or four amplifiers. It is [ccdproc](task:ccdproc),
with the same parameters, for frames where each part of the image has its own bias level:

```console
$ harwood quadproc obj.fits --output obj_ot.fits --overscan --trim
$ harwood quadproc '*.fits' --output red --overscan --trim --zerocor --zero Zero.fits \
    --flatcor --flat FlatV.fits
```

The image is taken apart by amplifier. In each part the bad pixels are replaced, the overscan of
that amplifier is fitted and subtracted, and the margins are cut. The parts are then put together,
and the bias, the dark and the flat are done to the whole. `--plan` shows the amplifiers it finds
and `--explain` the level of each.

## Where the amplifiers are

The header says. CTIO's Arcon writes `AMPLIST` with the names, `11 12 21 22`, and for each of them
the sections of its data, trim and overscan: `DSEC11`, `TSEC11`, `BSEC11` and so on. The first
digit counts from the bottom and the second from the left. Older headers have `NAMPSYX`, `2 2`,
and one `DATASEC`, `TRIMSEC` and `BIASSEC` for the image, which are shared among the amplifiers.
[quadsections](task:quadsections) writes the sections found, which is the first thing to look at.

- `--xskip1`, `--xskip2`, `--xtrim1`, `--xtrim2`, `--ytrim1` and `--ytrim2` move the margins of
  every amplifier: columns to leave between the data and the overscan, or at the far end of it,
  and columns and lines to cut from the edges of the image.
- The calibrations go through the same steps first, in memory. Raw ones can be given.
- An image that one amplifier read goes through as in ccdproc, so a night with both can be done
  in one run.
- The bad pixel file counts in the pixels of the CCD.

The uncertainty of each part is made with the gain and the read noise of its own amplifier, when the
header has them, as Arcon's `GTGAIN11` and `GTRON11`. `--gain` and `--readnoise` give one for all.

The gains are still different after this. The flat takes care of them, as each amplifier's part of
it is divided by its own; without a flat use [quadscale](task:quadscale).

## Against IRAF

The same pixels, header and log, for four amplifiers, two side by side and two one over the other,
with both kinds of header (28 runs), and in a real flat of the CTIO 0.9 m, of 2046 by 2048 pixels.
The same pixels too in three frames of the echelle of the CTIO 1.5 m, read by two amplifiers. What
is different:

- IRAF has all the corrections on. Here, as in ccdproc, each is asked for.
- IRAF writes over the images and over the calibrations. Here `--output` or `--inplace` is needed,
  and a calibration is never rewritten.
- IRAF reads the sections of each amplifier only if the header has `HDR_REV`. Without it, it stops at
  `biassec=[0:0,0:0]`. Here it is enough that `ASEC` and the others are there.
- A `CSEC` that is not the size of its `DSEC`, as in the CTIO 1.5 m's frames of 2010, is said, with the
  command that corrects it.
- `xskip1` and the other margins are parameters of IRAF's quadproc that it never reads.
- With an older header, IRAF writes `Overscan section is  with mean=`, with no section.
- IRAF refuses a bad pixel file unless it has the word `single_readout` in it.
- `--plan` is IRAF's `noproc`.
