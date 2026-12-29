Gives the wavelength and the slit position that fitcoords fitted at any pixel.

```console
$ echo "100 200" | harwood fceval STDIN STDOUT arcfit
100 200 100 6543.077049704738
$ harwood fceval points.txt out.txt arcfit,starfit
```

The input has x and y in its first two columns, in pixels of the frame *before*
[transform](task:transform). Each line of the output has them again, and the two
coordinates the fits give there. An axis with no fit keeps its pixel: above, the
fit is only of the wavelength, along y.

The names are the fits [fitcoords](task:fitcoords) wrote, `database/fc<name>`. Two
fits of the same axis are averaged, as transform does.

It answers questions such as "what wavelength is this line at, here?" without
resampling anything, and its output is what [geomap](task:geomap) takes to work out
a transformation of your own.

## With IRAF

With one fit for each axis the numbers are IRAF 2.18's. With two of the same axis
they are not, because IRAF's average is wrong:

- Two fits of the wavelength and none of the slit: IRAF adds one of them, divides
  by two, and gives half the wavelength. 6300 Angstroms come out as 3150.
- Two of the slit: the second is evaluated at the y of the line before.

Here it is the average the manual describes. A number is written as `61`, where
IRAF writes `60.99999999999999`.
