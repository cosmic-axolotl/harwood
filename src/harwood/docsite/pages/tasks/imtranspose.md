Transposes images: line j of the input is column j of the output.

```console
$ harwood imtranspose spectrum.fits turned.fits
$ harwood imtranspose "frame.fits[*,-*]" left.fits
$ harwood imtranspose "frame.fits[-*,*]" right.fits
```

With a section that runs backwards it turns the image a quarter: the second line
counterclockwise, the third clockwise. The pixels are moved, not resampled, and
keep their type. The input's own name writes over it.

The world coordinates go with the axes, rotated systems too, and so do the
variance and the DQ. In a cube every plane is transposed; IRAF does the first
and leaves the others at zero. For the other orders of a cube's axes,
[im3dtran](task:im3dtran).

The pixels and the world system are IRAF 2.18's in the nine sessions compared.
IRAF's `len_blk`, the size of its memory blocks, does not exist here.
