A field of vectors, as arrows. The two images have the parts of each vector along x and along y: a field of
velocities, the residuals of an astrometric solution, a polarization.

```console
$ harwood velvect vx.fits vy.fits
$ harwood velvect vx.fits[*:8,*:8] vy.fits[*:8,*:8] --title "Rotation of the gas"
$ harwood contour field.fits
$ harwood velvect vx.fits vy.fits --append
```

Each arrow starts at its pixel. The longest is as long as the distance between two pixels and the
others are in proportion, so they show the direction and how the size changes. How much the longest one
is, in the images' units, is written under the frame.

- `--append` draws the arrows over the last graph, in its axes: over a [contour](task:contour) of
  another image of the same size, each arrow is at its pixel. The key is not drawn then; the
  value of the longest arrow is printed.
- With more than some thirty arrows on a side nothing can be seen. A section with steps takes one in
  eight, as in the second line, and [blkavg](task:blkavg) gives the mean of each block, with less noise.
- One vector much larger than the others, as from a bad pixel, makes all of them dots.
  [imreplace](task:imreplace) takes it out.
- Pixels that are not numbers have to be replaced first.

## Against IRAF

Every arrow is IRAF's, to the unit of its metacode. IRAF writes the words of the key in the corner of
the page, one over the other; here they are by the arrow.
