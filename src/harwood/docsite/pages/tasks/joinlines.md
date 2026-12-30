Text files side by side: line 1 of each, then line 2 of each.

```console
$ harwood joinlines pos.txt stars.txt
10 20 A 12.1 0.3
30 40 B 13.4 0.8
```

It does not look at what is in the lines. If one file lost a star, every line after it is joined
to the wrong one. To join lists by position there is [xyxymatch](task:xyxymatch).

It stops at the end of the shortest file, and says so if others go on. `--no-shortest` goes to the
end of the longest, with `Missing` for what is not there. `--delim` is what goes between them.
A file for the output is added to, not written over.

## Against IRAF

IRAF cuts every line at 161 characters. Here they are whole, unless `--maxchars` says otherwise.
When the last line of a file has no newline, IRAF puts one more `Missing` after it.
