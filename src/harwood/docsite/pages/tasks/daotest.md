IRAF's `daotest`, ported: the daophot package run end to end on IRAF's own
test frame (`daophot$test/fits3.fits`, bundled with harwood), with IRAF's
parameters -- [daofind](task:daofind), [phot](task:phot),
[pstselect](task:pstselect), [psf](task:psf) (star 10 chosen by the cursor
file IRAF uses), [peak](task:peak), [group](task:group),
[grpselect](task:grpselect), [nstar](task:nstar), [allstar](task:allstar),
[substar](task:substar) and [addstar](task:addstar), one after the other,
each file put in the log.

```console
$ harwood daotest fits3
```

Its use is the comparison: the log can be held line by line to the one
IRAF's daotest writes, and the numbers are the same. The plot file IRAF
also makes is not written; look at the PSF with [seepsf](task:seepsf).
