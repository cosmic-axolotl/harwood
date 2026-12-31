Point at places of the last graph, and get a list of them.

```console
$ harwood contour m74.fits
$ harwood rgcursor > stars.txt
$ cat stars.txt
234.435 78.9292 1 : radius 7
67.2822 282.319 1 \40
766.252 344.224 1 a
```

The graph opens in the window. Every key is a line, with x and y in the graph's axes, the number
1 and the key, `\40` being the space. A click is a space. `:` takes a command to write in the list.
Ctrl-D, or closing the window, ends it.

A task that reads the cursor from a file takes this list. For one that wants only positions, take
the first two columns:

```console
$ harwood fields stars.txt 1,2 > stars.coo
```

It takes the last graph drawn by any task of [contour](task:contour)'s kind. On an image,
[rimcursor](task:rimcursor) does the same.

`--cursor` reads the lines from a file, without a window, and drops comments and blank lines.

## Against IRAF

The same lines. IRAF's cursor mode has keys that zoom and redraw, all in capitals; in the window the mouse
does that, and capitals are written in the list.
