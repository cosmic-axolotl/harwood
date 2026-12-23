StarFinder's pairing of two lists of stars: each star of the first list, in its order, with
the nearest of the second not yet taken, when it is within `--max-distance` pixels.

```console
$ harwood compare_lists night1.sf.ecsv night2.sf.ecsv --max-distance 1.5
```

The table has each pair's places in both lists, their coordinates (1-based) and the
difference; the mean difference is printed. [match_coord](task:match_coord) brings a list
onto another's frame first when they are rotated. When both lists have fluxes the table has
them too (`flux1`, `flux2`), for a colour-magnitude diagram:
[xstarfinder](task:xstarfinder) draws it. The same pairs as StarFinder's.
