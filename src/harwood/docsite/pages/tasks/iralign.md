Moves the frames of an [irmosaic](task:irmosaic) mosaic until the same star
falls on the same pixel in all of them.

```console
$ harwood irmosaic @frames.lis mosaic.fits mosaic.db 8 8
$ harwood iralign mosaic.fits aligned.fits mosaic.db stars.crd
$ harwood iralign mosaic.fits aligned.fits mosaic.db --alignment shifts --xshift 20 --yshift 18
```

`stars.crd` is a text file with pairs of lines: x and y of a star in one frame,
and on the next line the same star in the frame beside it, both in the mosaic's
pixels. Measure them in the window or with [imexamine](task:imexamine). A frame
no pair mentions takes the average shift of its row. The frame in the middle of
the grid does not move; `--nxrsub` and `--nyrsub` choose another.

`--alignment shifts` uses one step for all, how many pixels two neighbours
share. `--alignment file` reads the x and y shift of each frame, a line for each
in the order they were placed. The task prints those numbers: save them, correct
one by hand and run again.

```console
$ harwood iralign mosaic.fits aligned.fits mosaic.db stars.crd > first.txt
$ awk '/\[.*\[/ {print $3, $4, $6}' first.txt > shifts.txt
$ harwood iralign mosaic.fits aligned.fits mosaic.db shifts.txt --alignment file
```

`--trimlimits` is how many pixels to leave out at each side of a frame,
`"[left:right,below:above]"`, and not a section. Where frames overlap the later
one is on top; they are not averaged. For that, [imcombine](task:imcombine) with
offsets.

Checked against IRAF 2.18 in 109 sessions of this task, irmatch1d and irmatch2d.
Three things differ, because IRAF's result is wrong:

- the last one to three lines of a frame, when that many are left over a multiple
  of sixteen, come in IRAF from other lines of the frame;
- a frame with no star of its own may take a shift of 0;
- frames that irmosaic overlapped (`--nxoverlap` above 0) land that many pixels
  away from their places.

With no star between two rows, or two columns, of the grid IRAF leaves frames out
without a word; here you are told which star is missing.
