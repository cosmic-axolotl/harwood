The best focus of a telescope, from stars taken at several: one image for each focus, or several
exposures in one image, with the telescope moved between them.

```console
$ harwood starfocus f1.fits,f2.fits,f3.fits,f4.fits,f5.fits --focus 3000x50
```

The first image opens in the window. Point at a star and press `m`; `g` marks it and goes on; `q`
ends the marks, and the graphs come. Choose bright stars, alone and not saturated, over all of the
field: a parabola goes through the sizes of each, and the focus is the mean, by their light.

Without the window, `--imagecur` takes a file with the places, `x y` a line.

## Several exposures in one image

```console
$ harwood starfocus focus.fits --focus 3000 --fstep 50 --nexposures 7 --step 30 --direction=-line --gap end
```

Seven exposures, the star moved 30 pixels down in each, and twice that before the last, which
tells which end is which. Mark the star of the **first**. Each of these may be a keyword of the header.

## What the size is

| `--size` | |
|---|---|
| `Radius` | the radius with `--level` of the flux |
| `FWHM` | read off the profile, without a model |
| `GFWHM` | of the gaussian that fits the enclosed flux |
| `MFWHM` | of the Moffat that does; `--beta` fixes its beta |

`--scale` gives them in arcseconds. `--radius` must have all of the star at its worst focus. When the
narrowest is the first focus or the last, a warning says so: the best may be past it.

## The graphs

`b` has the best focuses over the field, `f` the size against the focus, `a` the sizes over
the field, `e` the enclosed flux, `p` the profiles and `z` one star. `d` leaves a star out; `x`
an image, a focus or a point. `:size`, `:level`, `:scale` and the others change it there. `?` lists all.

## Against IRAF

The same log and the same graphs. What IRAF's gets wrong is right here:

- `fstep` is ignored there with one exposure in each image;
- the graph of FWHM by level of the flux, `g`, is wrong there in 64 bits;
- after `:level` the sizes shown as `Radius` stay those of the old one;
- a star where the centring fails makes it try for ever in some modes. Here it is left out, and said.

[psfmeasure](task:psfmeasure) measures the same at a single focus.
