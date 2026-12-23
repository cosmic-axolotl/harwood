StarFinder's cut of the support of a PSF, as XImage_Support does it: beyond `--radius` pixels
from the peak everything is made zero; with `--threshold`, only the pixels at that value or
above it that are joined to the peak, side by side, are kept. With both, the circle comes
first.

```console
$ harwood image_support field.psf.fits field.psf.cut.fits --radius 25 --normalize
$ harwood image_support field.psf.fits field.psf.cut.fits --threshold 1e-5 --normalize
```

A PSF from few stars has, far from its peak, more noise than star; cut, that noise is not
added to the field with every star fitted. `--normalize` brings the PSF back to a total of 1,
as XStarFinder does after it: without it the fluxes would be off by what was cut. The same to
the last bit as StarFinder's.
