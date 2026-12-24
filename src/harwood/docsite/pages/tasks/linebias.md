[colbias](task:colbias) turned on its side: the bias lines averaged (or medianed)
column by column, a function fitted along the columns, and the fit subtracted
from each column.

```console
$ harwood linebias n1.fits n1b.fits --bias "[*,1025:1056]" --trim "[*,1:1024]"
$ harwood linebias n1.fits n1b.fits --bias "[*,1025:1056]" --median --function chebyshev --order 3
```

The parameters, the fit by hand, the log and what is written are colbias's.

A frame with an overscan on both sides goes through one and then the other;
give the second the first's output, and its sections in the trimmed image's
pixels:

```console
$ harwood colbias n1.fits a.fits --bias "[1025:1056,*]" --trim "[1:1024,*]"
$ harwood linebias a.fits b.fits --bias "[*,1025:1056]" --trim "[*,1:1024]"
```
