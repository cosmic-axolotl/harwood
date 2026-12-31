Turn the tabs of a text into blanks, so that its columns look the same in any program.

```console
$ harwood detab table.txt > straight.txt
```

A tab goes to the next stop. The stops are at columns 9, 17, 25 and so on, as in a terminal, and
`--tablist` changes them: `"5 +4"` is column 5 and then every 4, and `"9 20 31"` is those columns.

[entab](task:entab) does the opposite.

## Against IRAF

The same text. When a list of stops has ended, a tab here is one blank. IRAF fills the line with
a thousand of them, and loses what came after.
