Change some characters of a text into others, or take them out.

```console
$ harwood translit table.csv , " "
$ harwood translit names.txt a-z A-Z
$ harwood translit table.txt "[]()" --delete
$ harwood translit text.txt "^a-zA-Z" "\n"
```

The first turns commas into blanks, for a task that takes columns. The second makes a text upper
case. The third takes brackets out. The last puts each word on a line: `^` is every character but
those.

- The characters go in order: with `abc xyz`, a becomes x, b becomes y, and c becomes z.
- If the second set is shorter, its last character serves for the rest.
- `a-z` is a range between two digits, two small letters or two capitals. `\n` is the end of the
  line, and `\t` a tab.
- With `--collapse`, only one is written where the last character of the second set would come
  several times in a row. With `^` it is always so.

## Against IRAF

The same text when the characters are given in the order of the alphabet. IRAF sorts both sets, so
its `ba xy` makes a an x. IRAF also ignores `collapse` when the sets are of the same length.
