The words of a text, one a line.

```console
$ cat objects.txt
ngc660 m92 "bias frame"
m51
$ harwood words objects.txt
ngc660
m92
bias frame
m51
```

Blanks separate the words, and what is in quotes is one. In a word, `\n` is a new line and `\t` a
tab.

It turns a line of names into a list, for a task that takes one a line, or for `sort` and
[unique](task:unique). [table](task:table) does the opposite, and [tokens](task:tokens) also separates
the operators of a program.

## Against IRAF

The same words. When a quote is not closed, IRAF puts the end of the line in the word, and a blank
line comes after it.
