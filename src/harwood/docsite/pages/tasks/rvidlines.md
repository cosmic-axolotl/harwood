IRAF's `rvidlines` (noao.rv): the radial velocity of a spectrum from lines you
mark by hand. It is an older fork of `identify` that keeps the spectrum's own
wavelengths and fits a redshift instead of a dispersion: mark a line, give its rest
wavelength, and `f` gives z and the velocity; then the line list's other lines are
found where that redshift puts them, and the log gives each line's velocity with
the heliocentric correction from the header.

```console
$ harwood rvidlines galaxy.fits --ftype emission --coordlist lines.dat
$ harwood rvidlines star.fits --coordlist lines.dat --logfile star.log --autowrite
$ harwood rvidlines l0020.ms.fits --ftype gemission
$ harwood rvidlines slit.fits --section "middle line" --nsum 3
$ harwood rvidlines galaxy.fits --ftype emission --cursor keys.txt --answers names.txt --autowrite
```

What it does, as IRAF 2.18 does it:

1. Each line marked (`m`) is centred on the data: a weighted centroid over
   `--fwidth` pixels (`emission`, `absorption`), or a Gaussian on a straight
   background (`gemission`, `gabsorption`). You type its rest wavelength and a
   name; with `--coordlist` the list's nearest line within `--match` of where the
   redshift in hand puts it is offered.
2. `f`: z = (observed - rest) / rest for each line with a rest wavelength and a
   weight, their mean weighted by the weights (`u` sets one); Vobs = c z with
   c = 299792.5 km/s, its error the rms of the z's over sqrt(n - 1).
3. The heliocentric correction -- the Earth's rotation, its orbit and the
   barycentre's motion toward the star -- from DATE-OBS, UT, RA, DEC and EPOCH
   (`--keywpars` for other names) at the image's OBSERVAT or `--observatory`; when
   one is missing it is 0, said once.
4. `l` finds the list's other lines at that redshift (the `--maxfeatures`
   strongest), `y` every peak; each matched to the list at rest.
5. At the end, the log (`--logfile`) gets a table of the lines -- measured at rest,
   rest, residual, velocity, its residual, weight, name -- and Zobs, Vobs, Zhelio,
   Vhelio and HJD; and `database/id<image>` the features and the redshift, the
   same record identify writes. Both are asked first unless `--autowrite`.

The status line after each key is IRAF's: pixel, observed wavelength, observed at
rest, rest wavelength and the velocity residual (km/s; the redshift residual itself
when that is over 0.01).

## The keys

| key | what it does |
|---|---|
| `m` | mark a line near the cursor and give its rest wavelength and name |
| `f` | fit the redshift and velocity |
| `l`, `y` | the line list's lines at the redshift; every peak |
| `b` | several blended lines: the cursor on each, `q`, then two background points; Gaussians fitted together |
| `c`, `a` `c` | centre the line nearest the cursor again; all of them |
| `d`, `a` `d` | delete the nearest line; all |
| `u`, `t` | the current line's rest wavelength, name and weight; move it without centring |
| `.`, `n` `+`, `-` | the nearest, next or previous line |
| `z`, `p`, `w`, `r` | zoom on a line (`--zwidth`), back to the whole spectrum, the window, redraw |
| `j`, `k`, `o` | the previous, next or a given aperture (or line of a 2-D image) |
| `i` | forget the lines and the redshift |
| `q` | the log and the database, then on to the next image |

Colon commands, as IRAF's: `:show`, `:features [file]` (the log's table now),
`:read`, `:write` and `:add [image [ap]]` for the database, and `:coordlist`,
`:database`, `:labels` (none, index, pixel, coord, user, both), `:ftype`,
`:fwidth`, `:cradius`, `:threshold`, `:match`, `:maxfeatures`, `:minsep`,
`:zwidth`, `:nsum`; `:/` for the graph's own (gtools).

Once there is a redshift the graph's subtitle gives Vobs (or Vhelio) and its top
axis is in rest wavelengths.

## Held to IRAF

Every key and colon command, what it prints and warns of, the log and the database
records are IRAF 2.18's character for character on 21 sessions -- marks, line
lists, peaks, Gaussians and blends, absorption, a multispec's apertures, a long
slit, the questions at the end, the database read back -- and the graphs (the
window, the titles, the ticks and their labels, the Gaussians drawn) are held to its
metacode. IRAF's own ways are kept, because they decide what is written:

* moving to another aperture keeps the redshift in hand, and coming back gives the
  lines back but not their redshift; a record written at the end of a run with
  several apertures carries the redshift last in hand and the last aperture's
  aplow and aphigh;
* an aperture never seen keeps the lines of the one before when the database has
  no record of it;
* `y` gives an unmatched peak the name last matched;
* a redshift read back from the database has seven figures (a real);
* a record written during the run is not found by `:read` in the same run (the
  database's index is the one it opened with);
* after `:add`, the next line added clears the names of those past the old count.

Different from IRAF: `z` with no line zooms on nothing in IRAF (it reads before its
lines); harwood shows the whole spectrum. Not ported: `:image` (another image in the
same session: run it again) and a dispersion fit read from an identify record
(rvidlines never fits one).
