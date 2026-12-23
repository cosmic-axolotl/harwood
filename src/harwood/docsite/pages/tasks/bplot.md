IRAF's `onedspec.bplot`: [splot](task:splot) run over a list of spectra with nobody at the
keyboard. Every aperture of every image is plotted, or those of `--apertures`; the keys come
from cursor files, and what a key would ask is answered by a parameter.

```console
$ harwood bplot l0025.ms.fits
$ harwood bplot l0025.ms.fits,l0026.ms.fits --apertures 1,3 --cursor halpha.cur
$ harwood bplot cuar_transform.fits --apertures 129 --nsum 10 --cursor halpha.cur --pages last
```

A cursor file is what splot reads with `--gcommands`: `x y 1 key` a line, in the graph's
coordinates, or `x y 1 :command`. This one measures the equivalent width of Hα in every
spectrum, and labels it:

```
6540 1000 1 e
6590 1000 1 e
6563 0 1 :mabove Ha
0 0 1 q
```

With several files (`--cursor a.cur,b.cur`, or `@list`) the first spectrum takes the first,
the second the second, and they begin again when they end: one for each aperture, usually.

The questions splot's keys ask, and the parameters that answer them for the whole run:

| key | |
|---|---|
| `s` | `--boxsize` |
| `f` | `--constant` for `p` and `m`; `--spec2` for `+` `-` `*` `/` |
| `d` | `--linelist` for `f`; `--wavelength` for `t` |
| `p` | two of `--wstart`, `--wend` and `--dw` |
| `u` | `--wavelength` |
| `g` | `--next-image` |
| `i` | `--new-image`, and `--no-overwrite` to spare one that is there |
| `y` | `--star-name` |

With `{image}` and `{ap}` in it, `--new-image` gives each spectrum written a name of its own;
without them every one goes over the one before, as in IRAF.

Each graph is an SVG, `<image>.<aperture>.svg`, in this run's directory or in `--graphics`,
with the fits the keys drew over it. splot always draws the spectrum when it opens it, so a
spectrum whose keys redraw has more than one (`.1`, `.2`); `--pages last` keeps the last. The
measurements are printed and appended to `--save-file`, as splot's.

On 27 cases -- onedspec, multispec, bands, a long slit, cursor files in turn -- what it
prints, what it logs, the spectra `i` writes and each graph's window are IRAF 2.18's. Two
things are not, on purpose. A key whose question was given no answer stops the task and says
which parameter to give; IRAF goes on with an empty name or a zero. And `p` with one end and
`--dw` works the other end out: bplot.cl's own `wend = 0` is there taken for the end.
