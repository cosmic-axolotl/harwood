A row of an image, as a graph: the profile of a star, the light along a spectrum, the step at the
edge of the overscan.

```console
$ harwood prow obj001.fits 512
$ harwood prow obj001.fits 512 --wx1 300 --wx2 400 --logy
$ harwood prow obj002.fits 512 --append --marker lhist
```

- `--append` draws over the last graph, in its axes, to see two rows or two images together.
- `--wcs physical` counts the pixels in the image a section was cut from, and `--wcs world` has the
  header's coordinates, as the wavelength.
- `--pointmode` draws marks (`--marker`), and without it `--marker lhist` or `bhist` draws steps.
- A plane of a cube is a section: `cube.fits[*,*,3]`.

The graph goes to the window when there is a screen, and else to an SVG in the run's directory;
`--device name.svg` writes it there.

[prows](task:prows) takes the mean of some rows, [pcol](task:pcol) a column and
[pvector](task:pvector) a line at any angle. [implot](task:implot) goes from one to another with the
keys.

## Against IRAF

The window, the labels and every point of the graph are IRAF's. A window given from right to left
is ignored, as there. `--fill`, `--minrx`, `--minry` and the place on the page (`--vx1` to `--vy2`)
belong to IRAF's page and change little in harwood's.
