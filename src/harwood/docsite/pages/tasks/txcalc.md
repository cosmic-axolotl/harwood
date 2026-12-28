IRAF's `txcalc`: a field of a text catalogue computed again from the others.

```console
$ harwood txcalc obj001.mag xcenter "xcenter + 100."
$ harwood txcalc obj001.mag mag[1] "mag[1] - 0.12"
```

The field has to be there already, since the file's format has no place for a new one:
for that, make a table with [pconvert](task:pconvert) and use [tbcalc](task:tbcalc).
What is `INDEF` stays `INDEF`. Angles are in degrees. IRAF writes over its input; here
only when `--output` names it.
