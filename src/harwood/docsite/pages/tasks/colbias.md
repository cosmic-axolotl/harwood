Takes the bias off a frame line by line, from the columns that were read out with
no light: their average (or median) on each line, a function fitted along the
lines, and the fit subtracted.

```console
$ harwood colbias n1.fits n1b.fits --bias "[1025:1056,*]" --trim "[1:1024,*]"
$ harwood colbias n1.fits n1b.fits --bias "[1025:1056,*]" --function legendre --order 4 --logfiles bias.log
$ harwood colbias n1.fits n1b.fits --bias "[1025:1056,*]" --interactive
```

`--bias` says where the bias is and `--trim` what is written; empty, each is the
whole image. The fit is ICFIT's, order 1 of a cubic spline unless you say
otherwise, with points beyond 3 sigmas left out once. Leave out the first
columns of the overscan when they still carry charge from the last pixels of
the line.

`--interactive` opens the fit in the icfit window, one image at a time; what is
set for one is where the next starts. `--logfiles` appends each fit's
parameters, rms and rejected points to files, or prints them with `STDOUT`.

The output is real, and its world coordinates move with the trim. An input
given as its own output is replaced.

[ccdproc](task:ccdproc) does this as one of its steps, reads the sections from
the header and marks what was done, so that nothing is corrected twice. colbias
does the one operation, marks nothing that ccdproc reads, and will do it again
if asked. For a bias that runs along the columns, [linebias](task:linebias).

Sixteen sessions of the two tasks run in IRAF 2.18 give the same pixels, bit for
bit, the same world system and the same log, two of them fitted by hand from a
cursor file.
