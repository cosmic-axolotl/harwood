Puts the axes of a cube in another order. Each of `--new-x`, `--new-y` and
`--new-z` says which old axis goes there; by default x and z change places.

```console
$ harwood im3dtran cube.fits turned.fits
Image: cube.fits axes: [123] -> Image: turned.fits axes: [321]
$ harwood im3dtran cube.fits spectra.fits --new-x 3 --new-y 1 --new-z 2
Image: cube.fits axes: [123] -> Image: spectra.fits axes: [312]
```

In a cube with wavelength along z, the second makes each line of the output the
spectrum of one place in the sky. Several cubes take as many output names. The
input's own name writes over it.

The pixels are moved, not resampled. A section turns an axis round before the
axes change, which together make a rotation: `"cube.fits[-*,*,*]"` with the
default order is a quarter turn about y.

The world coordinates go with the axes: reference pixel, CD matrix, names,
units and projections, rotated or tilted systems too.

IRAF 2.18 ran the six orders on four world systems, and other cases of types,
sections and lists: pixels bit for bit and the same world coordinates. One
thing differs on purpose. For the orders 231 and 312 IRAF writes the inverse
order in the physical system (`LTMi_j`), so its physical coordinates are on the
wrong axes; harwood writes the right one. In a real cube, of
the MaNGA survey, IRAF's `listpixels` finds the original pixel in harwood's file and not in its
own. IRAF's `len_blk`, the size of its
memory blocks, does not exist here.
