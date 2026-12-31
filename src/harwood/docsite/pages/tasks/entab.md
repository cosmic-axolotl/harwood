Turn the blanks of a text into tabs wherever they reach a stop.

```console
$ harwood entab table.txt > smaller.txt
$ harwood detab program.c --tablist "9 +4" | harwood entab > program2.c
```

The second line takes a text with stops every 4 columns to one with stops every 8.

- The text looks the same only where the stops are the same.
- `--tablist` is as in [detab](task:detab), which undoes this.
- Blanks inside quotes are changed too, so take care with programs.

## Against IRAF

The same text.
