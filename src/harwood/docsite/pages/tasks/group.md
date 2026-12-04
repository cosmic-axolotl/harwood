IRAF's `group`, ported: it divides the stars of a photometry list into
groups that must be fitted together. Two stars share a group when the light
of one, at the other's fitting radius, exceeds `--critsnratio` times the
noise there. A star with no magnitude gets one from its peak, as in IRAF.

```console
$ harwood group m92010.fits m92010.mag m92010.psf.fits m92010.grp --psfrad 9 --fitrad 2.5
 Size of     Number of
  group       groups

       1          318
       2           34
       3            5
       4            1

Total of 405 stars in 358 groups
```

The `.grp` is what [nstar](task:nstar) reads. A group larger than
`--maxgroup` is one nstar will not fit: harwood warns, and the ways out are
a higher `--critsnratio`, splitting the big groups off with
[grpselect](task:grpselect), or [allstar](task:allstar), which regroups as
it goes.
