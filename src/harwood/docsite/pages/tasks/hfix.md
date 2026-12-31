Change a header as text, with an editor or a command. It is for what [hedit](task:hedit) cannot do: a
card that is not standard, or the same change to many cards at once.

```console
$ harwood hfix obj001.fits
$ harwood hfix 'obj*.fits' --command 'sed -i s/KPNO/OPD/ $fname'
```

With no command the header opens in your editor, `$EDITOR`, or in a window. In a command `$fname` is
the text file and `$image` the image. Quote it with `'`, or the shell changes the `$` first. The
command runs on your computer as if you had typed it: in `sh`, or in Windows's `cmd`, which has no
`sed`.

The cards that say how the pixels are stored, `BITPIX` and `NAXIS` among them, are not in the file:
with them wrong the image could not be read. A line that is not a card is left out, and a warning
shows it. A keyword has up to 8 capitals, digits, `-` or `_`, the `=` is in column 9, and a blank
comes after it.

`--no-update` leaves the image as it was, to try a command. If the command fails nothing is
written. In a file with extensions it is the first header; `obj.fits[1]` is another.

## Against IRAF

The same cards. IRAF drops a line that is not a card and does not say so.
