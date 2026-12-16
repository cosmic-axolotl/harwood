Resets one of an image's world coordinate systems to its default, as IRAF's
`wcsreset`: `physical` makes the physical system the logical one again (the
LTV and LTM keywords go), `world` removes the celestial or linear WCS, and any
other name removes that named system.

```console
$ harwood wcsreset obj001.fits world
```

Use it before [mkcwcs](task:mkcwcs) or [ccsetwcs](task:ccsetwcs) when a header
carries a WCS that is known to be wrong. The headers come out as IRAF 2.18
leaves them, keyword for keyword.
