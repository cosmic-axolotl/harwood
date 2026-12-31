Split a large file into smaller ones.

```console
$ harwood split big.txt part --nlines 500
part.001: 500 lines @ 1
part.002: 500 lines @ 501
part.003: 120 lines @ 1001
$ cat part.* > again.txt
```

A text is split in lines, and any other file in bytes, with `--nbytes`. The number after `@` is
the line, or the byte, where the piece begins.

- The pieces put together in order are the file, byte for byte.
- A piece of a FITS file is not a FITS file. To take one image out of it, use
  [imcopy](task:imcopy) with its extension, as `night.fits[2]`.
- If the file does not fit in `--maxfiles` pieces, the rest is not written, and a warning says so.

## Against IRAF

The same pieces of a text. Of other files, IRAF counts in pairs of bytes: it gives an odd file one
byte more, and its `@` is half of ours. It also lists an empty last piece, which it has deleted.
