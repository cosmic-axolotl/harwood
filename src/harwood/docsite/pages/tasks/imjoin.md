Puts images end to end along one of their axes: spectra into a longer one,
frames side by side or one above the other, cubes one behind the other.

```console
$ harwood imjoin a.fits,b.fits wide.fits 1
Join: a.fits size: 8 X 6  ->  wide.fits[1:8,1:6]
Join: b.fits size: 5 X 6  ->  wide.fits[9:13,1:6]
```

The last argument is the axis: 1 joins along x, 2 along y, 3 along z. The
images must have the same number of axes and the same size on every other one;
nothing is padded or resampled. A section cuts one to fit:

```console
$ harwood imjoin "a.fits[2:4,*],b.fits" piece.fits 1
```

The output holds the first pixel type, in the order short, ushort, int, real,
double, that holds every input, or the one `--pixtype` names; real values
written as integers are truncated toward zero. With an integer image among
real ones, the integers go through real, seven figures, as in IRAF.

The header and its world coordinates are the first image's. They are right
beyond its last pixel only when the next image carries on from there.

Twenty-two sessions run in IRAF 2.18 print the same, pixel type and pixels bit
for bit; and what IRAF refuses -- sizes, numbers of axes, an axis the images do
not have -- is refused before anything is written.
