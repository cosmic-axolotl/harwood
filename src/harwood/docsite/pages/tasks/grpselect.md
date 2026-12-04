IRAF's `grpselect`, ported: it keeps the groups of a [group](task:group) file
with between `min_group` and `max_group` stars, renumbered in order. The use
is to split a field: the small groups to [nstar](task:nstar), the big ones
to another pass or to [allstar](task:allstar).

```console
$ harwood grpselect m92010.grp small.grp 1 3
Selecting group:      1  of      1 star(s)
...
```
