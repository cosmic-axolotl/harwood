Break a program into its names, numbers, operators and strings, one a line, without the comments.

```console
$ cat code.cl
x = 3.5e-2 * (a + 1)   # a comment
$ harwood tokens code.cl
x
=
3.5e-2
*
(
a
+
1
)

```

A blank line is where a line ended; `--no-newlines` leaves them out. To count how many times each name is
in a script:

```console
$ harwood tokens script.cl --no-newlines | sort | uniq -c | sort -n
```

Comments go from `--begin_comment` to `--end_comment`, `eol` being the end of the line. For C:

```console
$ harwood tokens prog.c --begin_comment '/*' --end_comment '*/'
```

`--no-ignore_comments` keeps them. A string is written in quotes, with `\n` for a new line.

[words](task:words) breaks only at the blanks.

## Against IRAF

The same tokens, but for these:

- IRAF never ends with a comment of more than one line.
- It writes the string before in the place of an empty one.
- It takes `"#"`, in quotes, for the beginning of a comment, and does not see that `#---` is one.
