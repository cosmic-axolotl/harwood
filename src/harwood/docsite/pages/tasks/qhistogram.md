The histograms of the parts of an image that each amplifier read, on one page, each where its part
is on the chip:

```console
$ harwood qhistogram flat1.fits
$ harwood qhistogram zero1.fits --window biassec --plotfile zeros.svg
```

The parts of a flat sit at different values when the gains differ. A histogram with gaps in it, at
regular steps, is a converter that skips values.

- `--listout` writes the bins, for another program.
- `--z1`, `--z2`, `--nbins`, `--binwidth`, `--autoscale`, `--top-closed` and `--hist-type` are those of
  [imhistogram](task:imhistogram).
- `--window` and `--section` are those of [quadsections](task:quadsections).

The page opens in a window, where `q` closes it. Without a screen, or with `--plotfile`, it is an SVG
file.

## Against IRAF

The same bins. IRAF fills its page from the top left corner in the order of the amplifiers, so that the
lower left one is drawn above; here each is where it reads.
