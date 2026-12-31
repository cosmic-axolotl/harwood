Takes the second spectrum of each pair from the first, for spectra kept one to a file:

```console
$ harwood subsets n 1-8 diff                 # n.0001 - n.0002, n.0003 - n.0004...
```

The header is the first one's. The counts are subtracted as they are, so the two should have the
same exposure; when they do not, the run says so. For an object and its sky use
[bswitch](task:bswitch), which works in counts per second.

A record left without its pair is ignored, and said.

## Against IRAF

The same pixels and the same lines.
