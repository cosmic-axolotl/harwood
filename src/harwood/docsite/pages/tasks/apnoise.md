Measures how far the pixels of a frame scatter about the model of its spectra, at each level of
brightness, and compares it with what the detector should give.

```console
$ harwood apnoise star.fits noise.txt --gain 2 --readnoise 5
$ harwood apnoise star.fits noise.txt --gain GAIN --readnoise RDNOISE --device noise.svg
```

## What is done

1. The apertures are found, or taken from `--references`, sized and traced, and the profile is
   modelled, as [apall](task:apall) does with variance weights.
2. The pixels are put in `--nbins` bins by the brightness of the model, from `--dmin` to
   `--dmax`.
3. In each bin, the scatter of the frame about the model is `sigma`, and `error` is how well it
   is known. A bin with ten pixels or fewer has none.
4. `expected` is the root of (readnoise/gain)² + counts/gain.

`--device stdgraph` draws both, or `--device name.svg` writes the graph.

## How to read it

- **The points follow the curve**: the gain and the read noise are right, and so are the
  weights and the errors of an extraction made with them.
- **Above it at the faint end**: the read noise is higher than you said.
- **Above or below by the same factor everywhere**: it is the gain.
- **Above it more and more where it is bright**: the profile does not follow the spectrum, or
  the frame needs its flat. Neither is cured by another gain.
- **One bin far above its neighbours**, with a large error: cosmic rays.

## With IRAF

IRAF's numbers, read back from the graphs of four sessions, come out here to the graph's
resolution when its two mistakes are repeated. The task does not repeat them:

- With a background, IRAF adds to the model the sky of other pixels of the line, a few to the
  left. Where the sky is flat it is the same; where it is sloped, or has a neighbour, the
  scatter comes out wrong.
- The error of IRAF's bars mixes the square of the scatter with its fourth power, and gives
  bars several times too long. The bar drawn is also half of what was computed. Here the error
  is the usual one: with well-behaved noise, sigma/√(2n).

IRAF draws the graph and lets you change the gain and the read noise in it, with `:gain` and
`:readnoise`. Here the numbers go to a table, and you run it again with others.
