[rmode](task:rmode) over pixels made integers first, as [fmode](task:fmode) does with a window.

```example
title: The sky around each pixel
run: harwood frmode red/obj001.fits sky.fits 5 8 --zmin 0 --zmax 2000 --zhireject 400
after: reduced
output: |
  -> sky.fits
```

In IRAF it is the faster of the two. In harwood both take the same time, and
[rmode](task:rmode) loses nothing: prefer it, and keep this one for a script brought from IRAF.
The pixels are IRAF 2.18's, a real frame of M92 included.
