A text in upper case.

```console
$ harwood ucase names.txt > NAMES.TXT
$ harwood ucase a.txt b.txt
```

With one file the text goes to the screen or to the `>`. With more, each goes to a file of its own:
`a.txt.uc` and `b.txt.uc`. The files given are never changed.

## Against IRAF

The same text. Letters with an accent are changed too; IRAF leaves them.
