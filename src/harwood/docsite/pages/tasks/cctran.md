Transforms the coordinates in a text file through a plate solution, from
pixels to sky (`--forward`) or back, as IRAF's `cctran`. The solution comes
from a [ccmap](task:ccmap) database (`--database`, `--solutions`) or from the
parameters (`--xref`, `--xmag`, `--projection`…).

```console
$ harwood cctran stars.xy --output stars.radec --database plate.db --solutions obj001.fits
```

`--geometry` picks the linear part alone or the whole fit. Lines that are not
coordinates are copied through. The output is IRAF's to the last digit, the
Newton inversion from sky to pixels included.
