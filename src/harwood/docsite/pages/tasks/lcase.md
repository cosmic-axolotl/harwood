A text in lower case.

```console
$ harwood lcase NAMES.TXT > names.txt
$ harwood lcase A.TXT B.TXT
```

With one file the text goes to the screen or to the `>`. With more, each goes to a file of its own:
`A.TXT.lc` and `B.TXT.lc`. The files given are never changed.

## Against IRAF

The same text. Letters with an accent are changed too; IRAF leaves them.
