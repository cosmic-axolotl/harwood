Makes the cosmic rays of a mask wider. A detector finds the bright middle of a cosmic ray; its
fainter edge is under the limits, and stays in the image.

```example
title: Every pixel around a cosmic ray, corners too
run:
  - harwood crmedian red/obj001.fits "" --crmask hits.fits --var0 6.25 --var1 0.5
  - harwood crgrow hits.fits wide.fits --radius 1.5
after: reduced
output: |
  -> wide.fits
```

| `--radius` | each pixel grows to |
|---|---|
| 1 | a plus: itself and the 4 at its sides |
| 1.5 | a square of 3 x 3 |
| 2 | the 13 pixels within 2 |
| under 1 | itself |

`--inval 1` grows only the pixels with 1, and `--outval 9` gives what has grown the value 9,
the pixels it grew from included. The mask's own name as output writes over it.

What grows covers other values it reaches, as in IRAF, whose manual says that only zeros
change. If a mask has cosmic rays and objects, grow first what matters less.

After it, [crfix](task:crfix) takes the cosmic rays out of the image.

The masks are IRAF 2.18's, for a `.pl` or an image. One differs: IRAF does nothing to a mask
with no more lines than the radius, one of a spectrum among them; here it grows.
