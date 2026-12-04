IRAF's `geomap`, ported: from lists of matched positions -- `xref yref xin
yin` on each line, as [xyxymatch](task:xyxymatch), [wcsxymatch](task:wcsxymatch)
or [skyxymatch](task:skyxymatch) write them -- it fits the transformation
from the reference frame to the input frame and appends it to a database,
one record per list, for [geotran](task:geotran), [gregister](task:gregister)
and [geoxytran](task:geoxytran).

```console
$ harwood geomap igal.match igal.db --xmin 1 --xmax 64 --ymin 1 --ymax 64 --fitgeometry rotate

Coordinate list: igal.match  Transform: igal.match
    Results file: 
Coordinate mapping status
    X fit ok.  Y fit ok.
    Xin and Yin fit rms: 3.220469E-4  3.908907E-4
Coordinate mapping parameters
    Mean Xref and Yref: 30.5  25.5
    Mean Xin and Yin: 30.9845  24.90144
    X and Y shift: 11.9317  59.79399  (xin  yin)
    X and Y scale: 1.  1.  (xin / xref  yin / yref)
    X and Y axis rotation: 101.26144  101.26144  (degrees  degrees)
```

The printout, the record and the results file are IRAF's.

- `--fitgeometry`: `shift`, `xyscale`, `rotate`, `rscale`, `rxyscale`, or
  `general` (polynomial surfaces of `--xxorder` etc., with the higher-order
  residual stored as a second surface).
- `--maxiter` passes reject points beyond `--reject` sigma.
- `--calctype real` (IRAF's default) fits in single precision, as IRAF does;
  `double` when the coordinates are large.
- `--xmin`..`--ymax` set the range the surfaces are normalized over; empty,
  the list's own. Give the image's size when the record will resample it.
