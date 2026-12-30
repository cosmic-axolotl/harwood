IRAF's `mkexamples`: an image to try a task on, whose answer is known. With the same seeds the
images are IRAF's.

```example
title: A globular cluster of five thousand stars
run: harwood mkexamples globular cluster.fits
output: |
  example: globular
  -> cluster.fits
```

| | |
|---|---|
| fields | `galcluster` `galfield` `globular` `starfield` |
| spectra | `henear` `henear1d` (arcs without wavelengths), `heneardc` (with them), `spectrum` (stars) |
| echelle | `ecarc` `ecarcdc` (thorium, extracted, without and with wavelengths), `ecarc2d` (the frame), `echelle` (a star, extracted), `ecobj2d` (its frame) |
| frames | `lsarc` `lsobj` `lsgal` (long slit: an arc, a star, a galaxy), `longslit`, `multifiber` |

`--oseed` changes the objects and `--nseed` the noise. In `henear`, `heneardc` and `spectrum`,
`--oseed` is how many spectra there are, and in `longslit` which frame: 2 is a hot star without lines, 3
the sky, 4 a flat field, 5 an arc, 6 a galaxy, and any other a star. So `longslit` with seeds 4 and 5
and `lsobj` are a small night to reduce.

Each is made by the other tasks of the package with fixed parameters, and `--comments` puts
them all in the header, the list of objects too.
