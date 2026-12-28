Changes the pixels of an image by hand: a cosmic ray replaced by the sky around it,
a bad column interpolated over, a star copied somewhere else. In the window with
the cursor, or from a file of keys.

```console
$ harwood imedit obj001.fits --output clean001.fits
$ harwood imedit obj001.fits --output clean001.fits --radius 3 --sigma 0
$ harwood imedit @night.lis --cursor bad.cur --output clean/
$ harwood imedit obj001.fits --cursor regions.txt --fixpix --search 0
```

What is put there is invented. It makes a frame easier to look at or to fit, but it
is not a measurement: the pixels changed are flagged in the DQ of the output, so
that photometry can leave them out. For cosmic rays all over a frame,
[cosmicrays](task:cosmicrays) finds them itself; for a detector's bad pixels,
[fixpix](task:fixpix) takes them from a mask.

## Keys

| | |
|---|---|
| `b`, `a` | replace a spot, a rectangle, by a surface fitted to the ring around it |
| `c`, `l` | interpolate a rectangle across columns, across lines |
| `f` | interpolate across a line drawn between two points (a satellite's trail) |
| `d`, `e`, `v` | set a rectangle, a spot, a line to `--value` |
| `=`, `<`, `>` | set every pixel equal to this one, as low, as high, to `--value` |
| `m`, `n` | copy a spot to a second position, in place of what is there or added to it |
| `j`, `k` | put the input's pixels back in a rectangle, in a spot |
| `u`, `i` | undo the last change (and redo it); start over |
| space, `p` | statistics of the spot and its background; the pixels as well |
| `s`, `g` | surface plot around the cursor; of the last change, before and after |
| `t`, `+`, `-` | search for a minimum or a maximum; a larger, a smaller radius |
| `E`, `P`, `1`-`9`, `0` | zoom into a rectangle, zoom out, move, the whole image |
| `q`, `Q` | end and save; end without saving |

Rectangles and lines take two positions, with the same key at each. In the window
`Z` goes back to the whole image, as everywhere in harwood; the wheel zooms.

Before anything is changed the region moves to the brightest pixel within
`--search`, so the cursor only has to land near a cosmic ray. For a dead pixel give
a negative radius, or press `t`; for a rectangle placed exactly, `:search 0`.

`:radius 3`, `:value 1`, `:sigma 5` and the rest set a parameter at the cursor, and
without a value show it.

## Noise

With `--sigma` left out, residuals of the background are drawn at random and added,
so that the patch has the grain of its surroundings. `--sigma 0` adds none, and any
other value that much gaussian noise. The random numbers begin the same in every
run, so a file of keys always gives the same image.

## Doing it again

A session in the window leaves its keys in a `.cur` file in the run's directory, and
`--cursor` with that file repeats it. `--logfile` writes IRAF's log, which has the
positions the search moved to: to repeat that one, set the search to 0 first.

## Against IRAF

IRAF 2.18 gives the same pixels, the same statistics and the same log. It differs
where it goes wrong: its `=`, `<` and `>` change nothing unless `maxvalue` is set;
its statistics after a change may still read the old pixels; it adds noise to a
region it could not replace; and it writes over the input when no output is named,
where harwood writes a new file.
