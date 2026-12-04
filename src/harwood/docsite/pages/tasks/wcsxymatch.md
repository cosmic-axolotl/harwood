IRAF's `wcsxymatch`, ported: points matched through the world coordinate
systems instead of through the stars. A grid over the reference image (or
the positions of `--coords` files) goes through the reference's WCS to the
sky and back through the input's WCS to pixels, giving the matched lists
[geomap](task:geomap) fits. Both images must share the same celestial system;
for different ones use [skyxymatch](task:skyxymatch).

```console
$ harwood wcsxymatch iicrs.fits rfk5.fits --nx 3 --ny 3

# Reference image: rfk5.fits  Input image: iicrs.fits
# 	Coords: grid
...
     1.000       1.000         3.535       1.927     10:00:02.1   19:59:35.8
    30.500       1.000        33.017       0.898     10:00:00.0   19:59:35.8
```

The lines are IRAF's, formats included.

- `--wcs physical` matches in physical coordinates instead of world.
- `--transpose` swaps the world axes of the input.
- `--xunits hours` reads right ascensions in hours from coords files.
- One output file per input, or the standard output.
