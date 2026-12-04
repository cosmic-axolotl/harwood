IRAF's `pfmerge`, ported: several photometry lists concatenated as they are
into one, keeping the first file's header. The lists may come from
different tasks -- an [allstar](task:allstar) `.als` and an
[nstar](task:nstar) `.nst`, say -- and the result can be fitted in one pass.

```console
$ harwood pfmerge a.als,b.nst merged.als
Merging photometry file a.als into merged.als
Merging photometry file b.nst into merged.als
```

The first list's columns name the output's: merge lists of the same kind
when you can.
