[imedit](task:imedit) under the name IRAF gives it among the cosmic ray tasks: the same
parameters, the same keys, the same pixels. For the few cosmic rays the detectors leave, or an
image where they take too much.

```console
$ harwood credit obj001.fits --output clean.fits
```

Put the cursor on a cosmic ray and press `b`: the pixels within `--radius` of it are replaced
by the background around them, with its noise. `u` takes the last one back, `q` ends and
writes. The rest of the keys are in [imedit](task:imedit)'s page, and `?` lists them.

A list of positions does the same without a window:

```console
$ cat hits.txt
102 340
511.5 87
$ harwood credit obj001.fits --output clean.fits --cursor hits.txt
```

Each line has x and y, and the key is `--default`, `b`.

For many images, or many cosmic rays, begin with [cosmicrays](task:cosmicrays) or
[craverage](task:craverage).
