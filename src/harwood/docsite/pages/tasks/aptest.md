IRAF's `aptest`: the apphot package run end to end on IRAF's own test frame
(`apphot$test/fits3.fits`, which comes with harwood) and with IRAF's
parameters -- [daofind](task:daofind), [center](task:center),
[fitsky](task:fitsky), [qphot](task:qphot), [phot](task:phot),
[wphot](task:wphot), [polyphot](task:polyphot), [radprof](task:radprof) and
[fitpsf](task:fitpsf), one after the other, each one's file put in the log.

```console
$ harwood aptest fits3
```

IRAF leaves the log for you to read. harwood also has the log IRAF 2.18 wrote,
and compares the two line by line: the run says how many lines of each task are
unlike, and it should be none. Numbers less than a part in 100 000 apart count as
the same. It is a way to know that an installation measures what it should.

It leaves the image and the log, `fits3.fits` and `fits3.log`, and does not
write over either. IRAF's plot file is not made: `radprof --interactive` draws
the profiles. For the daophot package there is [daotest](task:daotest).
