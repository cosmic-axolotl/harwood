IRAF's `pdm`, phase dispersion minimization: the period of a star observed when it could be,
with gaps and nights missing, where a Fourier transform does badly.

```console
$ harwood pdm star.dat --minp 0.2 --maxp 2 --ntheta 2000 --plotfile star
significance at this minimum = 1.
minimum period searched =  0.200000003, maximum =           2.
period = 0.7308216564, amplitude =       0.8439, epoch =    120.84348
```

The file has the time and the magnitude, and the error if there is one; magnitudes alone are
taken as evenly spaced. `--plotfile` gives three graphs: the data, theta against the period,
and the phase curve at the best one.

## What theta says

At each trial period the data are folded and cut into bins of phase; theta is the variance
within the bins over that of all the data. Near 1, the period is no better than any other.
A deep, narrow minimum is a period. Twice and three times the period have minima too, and so
do the aliases of one observation a night (1/P + 1, 1/P - 1): look at the graph, not only at
the smallest number.

The significance is the part of a hundred shuffles of the data that do worse *at that
period*. The search tried hundreds, so a 1 is less than it seems.

The steps must be fine: over a long series, a small change of the period turns the last
points by a whole cycle. When it is so the command says what `--ntheta` to use.

[lombscargle](task:lombscargle) looks for the same period by fitting sines: a good check, and
better for a smooth curve; pdm is better for one with a sharp rise or an eclipse.

## By hand

`--interactive` opens the graph. `k` shows theta against the period and `i` against the
frequency; `p`, with the cursor on a minimum, the phase curve there; `d` and `u` delete and
undelete a point; `,` and `.` set the limits at the cursor and `k` searches again; `f` fits
the curve with icfit, and `j` takes that fit away to look for a second period in what is left.
`?` lists all of them. `--cursor` reads the keys from a file, as IRAF does.

`x` takes a straight line away first, for a slow drift. `--autoranges` folds each season by
itself, when the star may have changed between them.

## What is not as in IRAF

Phase 0 is the epoch, the time of the largest number: of a magnitude, the faintest point. IRAF
cuts that epoch to a whole number, and its curve starts anywhere.
On a graph against frequency, `m` gives the period and the frequency in their places, and `,`
and `.` set the right end. With no limits the batch uses those that IRAF's `k` would, where
IRAF's stops.
