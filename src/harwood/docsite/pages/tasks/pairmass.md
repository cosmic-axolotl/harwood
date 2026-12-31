The airmass of an object through a night: when it is highest, and until when it is worth observing.

```example
title: M92 from Kitt Peak, in June
run: harwood pairmass 17:17:07 43:08:12 1998 6 15 --listout --observatory kpno
output: |
  Airmass for 6/15/1998
  Kitt Peak National Observatory
    0:00	  1.0199
    0:15	  1.0195
    0:30	  1.0218
```

Without `--listout` it is a plot, in the window or, where there is no screen, in an SVG. `--device
name.svg` writes it there.

`--timesys` is the time along the plot: `standard`, the site's own, `universal` or `sidereal`. The
hours before midnight are negative, and `--wx1` and `--wx2` choose them. The list stops at the
airmass of `--wy2`, 5 if nothing is said.

The coordinates are precessed from `--epoch` to the date. `--observatory` is one of
[observatory](task:observatory)'s; empty is the one of this reduction. A negative declination goes
after `--`: `harwood pairmass --observatory ctio -- 5:35:17 -5:23:28 2026 12 30`.

For the airmass of images already taken there is [setairmass](task:setairmass).

## Against IRAF

The same list and the same plot.
