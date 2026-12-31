The gain and the read noise of a detector, from two flats and two biases. The header often has
neither, or has the ones of another amplifier.

```example
title: The gain and the read noise of the sample night's camera
run: harwood findgain flat001.fits flat002.fits bias001.fits bias002.fits --section [10:90,10:90]
output: |
  Gain       =  2.00 electrons per ADU
  Read noise = 10.07 electrons
```

Photons scatter as the square root of how many they are. The scatter of the difference of the two
flats is in ADU, and only one gain makes it that of so many electrons. What the detector does the
same way every time, dust and pixels more or less sensitive, cancels out in the difference.

- The two flats must have the same exposure, and the same lamp. When their levels differ a warning
  says so.
- `--section` should be a clean part, evenly lit, without overscan or bad columns.
- The images must be raw. Combined, divided or rescaled ones have another noise.
- Do it with several pairs: how much the answers differ is the error of the gain.

What is `--nclip` times clipped at `--lsigma` and `--usigma` is cosmic rays and bad pixels.

## Against IRAF

The same numbers. IRAF's divides by zero when the two flats are the same file; here it says so.
