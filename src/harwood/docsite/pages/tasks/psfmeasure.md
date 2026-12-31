The size and the shape of the stars of an image, and how they change over the field.

```example
title: Three bright stars of a frame
run: harwood psfmeasure red/obj001.fits --imagecur bright.coo --iterations 1 --no-interactive
after: reduced
output: |
  red/obj001.fits   74.67   38.27    0.02   2.884    0.01     -65
  Average full width at half maximum (FWHM) of 2.9042
```

In the window, point at each star and press `m`, and `q` to end. `--imagecur` takes the places from
a file, `x y` a line. `--coords center` measures the star in the middle of the image, or of a section
of it as `red/obj001.fits[29:49,67:87]`.

The flux inside each radius, above the sky around, grows until the star ends, and how fast it
grows is the size. `--size` and the other parameters are those of [starfocus](task:starfocus).

Each star is measured twice: the second time in three times the FWHM found. In a crowded field, as this
one, a neighbour gets in, and the star comes out as wide as the two. IRAF's does the same and says nothing;
here a warning tells which, and `--iterations 1` keeps to `--radius`.

The graph `a` has the stars over the field, with circles as large as they are wide and their
ellipticities. Sizes that grow to one side are a tilted detector; ellipses all the same way are
the tracking; ellipses around the centre are the optics. `t` puts the size against the distance to the
centre, and `m` against the magnitude: if the bright ones are wider, they are saturated. `--saturation`
finds those, and `--ignore_sat` leaves them out.

[imexamine](task:imexamine) measures one star at a time while the image is looked at.

## Against IRAF

The three stars above are IRAF's to the last digit, with one iteration and with two. For the rest, as in [starfocus](task:starfocus).
