StarFinder's rotation and shift between two lists of stars: list 2 brought onto list 1's
frame.

```console
$ harwood match_coord frame1.sf.ecsv frame2.sf.ecsv ref.coo --output frame2.matched.ecsv
$ harwood match_coord frame1.sf.ecsv frame2.sf.ecsv ref.coo --xshift 12 --yshift -3 --angle 1.5
```

The reference stars (two or more, at their places in list 1) are matched to the nearest star
of each list, list 2 moved by the first guess (`--xshift`, `--yshift`, `--angle`); the shift
and angle that bring those of list 2 onto those of list 1 are fitted by Newton-Gauss, and
list 2 is written with them applied. Two reference stars that fall on the same star, or a fit
that does not converge, stop it: give stars far apart, or a better guess.
[compare_lists](task:compare_lists) pairs the lists then. The same as StarFinder's to 1e-5
pixel.
