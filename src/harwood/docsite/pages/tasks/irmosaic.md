Puts frames side by side on a grid, in the order they were taken, to look at a
whole sequence at once or as the start of an alignment.

```console
$ harwood irmosaic @frames.lis mosaic.fits mosaic.db 8 8 --corner lr --raster
$ harwood irmosaic n1.fits,n2.fits,n3.fits grid.fits grid.db 2 2 --null-input 3
```

After the output come the database and the frames along x and along y. `--corner`
is where the first frame goes, `--direction` whether the next ones follow along
the row or up the column, and `--raster` is for a telescope that came back the
way it went. `--null-input` names the places left empty, by their turn.

`--trim-section` places a part of each frame, and can turn it over: `"[*,-*]"`.
`--median-section` with `--subtract` takes its median off each frame. Between
frames there is a gap of one pixel with the value `--oval`; a positive
`--nxoverlap` makes them share columns instead.

No pixel is resampled, and the mosaic has no world coordinates. The database is
the text file that [iralign](task:iralign), [irmatch1d](task:irmatch1d) and
[irmatch2d](task:irmatch2d) start from; for them, leave the gap between frames.
To combine frames by their coordinates, [imcombine](task:imcombine)
with offsets.

The pixels and the database are IRAF 2.18's in 32 sessions, the 16 ways of
filling the grid among them. With `--nimrows` larger than the grid IRAF leaves
the last line at zero; here it has the border's value. Frames of different sizes
are refused.
