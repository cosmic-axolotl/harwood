IRAF's `pttest`: every task of ptools run on the two catalogues that come with IRAF, and
everything they write put in one log.

```example
title: The whole package, on IRAF's catalogues
run: harwood pttest check
```

`check.log` is the log IRAF writes, line for line; `check.plot.text_1.svg` and the
others are [pexamine](task:pexamine)'s two plots, for the text catalogue and for the
table. IRAF 2.18's own `pttest` stops half way, because its `istable` does not take the
table it has just made for one; the log this one is held to came from the same script
with the table called `.tab`.
