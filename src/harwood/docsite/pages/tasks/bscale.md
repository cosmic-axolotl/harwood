Takes a zero point off images and divides them by a scale:
(image - bzero) / bscale. Each of the two is a number, or the `mean`, `median`
or `mode` of the image.

```console
$ harwood bscale sky.fits norm.fits --bscale mode
sky.fits -> norm.fits  using bzero: 0.  and bscale: 3123.499
    mean: 3119.643  median: 3117.593  mode: 3123.499      upper: INDEF  lower: INDEF
$ harwood bscale n1.fits n1s.fits --bzero median --section "[20:100,20:100]" --lower 0
```

The first makes a flat field of a sky frame. The statistics come from a sample
of one pixel in ten along each axis; `--step 1` takes them all. An axis named in
`--section` is sampled whole unless it says a step, as in `"[1:500:5,*]"`.
`--lower` and `--upper` leave pixels out of the statistics, not out of the
image.

The output keeps the input's pixel type. Scaling a frame of whole numbers to a
level of 1 would leave only 0 and 1: harwood says so; make the frame real first
with [imcopy](task:imcopy) `--pixtype real`.

Seventeen sessions of IRAF 2.18 give the same pixels, bit for bit, and the same
lines. Two defects of IRAF's are not copied: with a section that runs backwards
it measures memory it never wrote, and on an axis shorter than the step it
counts one pixel and reads them all.
