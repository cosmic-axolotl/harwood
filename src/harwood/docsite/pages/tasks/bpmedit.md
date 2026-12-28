Edits the bad pixel mask of an image, the file its `BPM` keyword names, with
[imedit](task:imedit)'s keys. The window shows the image, with the mask drawn over
it.

```console
$ harwood bpmedit obj001.fits --value 1
$ harwood bpmedit obj001.fits --cursor edits.cur
$ harwood bpmedit obj001.fits --value 1 --output new.pl
```

| | |
|---|---|
| `d`, `e`, `v` | set a rectangle, a spot, a line to `:value` |
| `=`, `<`, `>` | set every pixel with this value, or as low, or as high, to `:value` |
| `u`, `i` | undo; start over |
| `+`, `-` | a larger, a smaller radius |
| `D` | hide the mask, to see the pixels under it |
| `q`, `Q` | end and save; end without saving |

`:value 1` marks and `:value 0`, the default, as in IRAF, clears. `:minvalue 1`
leaves alone the pixels that are good, so a whole region can be given another value
without marking its surroundings.

The mask is written over the old one, since the image knows it by name; the old one
is kept in the run's directory. `--output` writes it elsewhere and leaves both the
mask and the keyword alone.

IRAF 2.18 gives the same mask when it is a FITS image. In a `.pl` it loses part of
the regions next to the one edited, and harwood does not.
