Pairs a list of pixel positions with a catalogue of sky positions, as IRAF's
`ccxymatch`: the catalogue is projected about `--lngref`/`--latref` onto the
image's plane, and the lists are matched like [xyxymatch](task:xyxymatch),
by triangles or within `--tolerance` arcsec, starting from `--xin`, `--xmag`,
`--xrotation`… or from tie points (`--refpoints`).

```console
$ harwood ccxymatch obj001.coo catalog.txt matched.txt --lngref 150.125 --latref 2.3333 --xmag 0.5 --ymag 0.5 --tolerance 2
```

The matched list -- pixel and sky positions side by side -- is what
[ccmap](task:ccmap) fits. Each pair, the transformation and the header are
IRAF's, IRAF's quirks included: a second input list against the same
catalogue starts from the triangles the first one left.
