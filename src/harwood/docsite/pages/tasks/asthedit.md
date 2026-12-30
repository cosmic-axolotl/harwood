IRAF's `asthedit`: header keywords worked out from other keywords, with
[astcalc](task:astcalc)'s functions. In a statement a name is a keyword: naming it reads it,
giving it a value writes it, and alone on a line it is deleted. A name with `$` is a variable
and goes to no header.

```console
$ cat night.dat
$site = "kpno"
st = mst (@'date-obs', ut, obsdb ($site, "longitude"))
airmass = eairmass (ra, dec, st, exptime, obsdb ($site, "latitude"))
observer = "RG"
tempkey
$ harwood asthedit obj*.fits --commands night.dat --verbose --no-update
$ harwood asthedit obj*.fits --commands night.dat
```

A keyword with a `-` is written `@'date-obs'`. `--verbose --no-update` shows each keyword's
old and new value and writes nothing: run it first. What a keyword said before is kept in
HISTORY, and an image where a statement fails is left as it was.

## A value for each image

`--table` is a text file with a line for each image, and `--colnames` names its columns:
the statements have them as `$name`.

```console
$ cat fields
"NGC 6341" 17:17:07 43:08:12
"NGC 6205" 16:41:41 36:27:36
$ harwood asthedit a.fits,b.fits --table fields --colnames "obj r d" --do 'object = $obj; ra = $r; dec = $d'
```

A shorter table stops the task at the first image without a line, with IRAF's `Premature
end-of-file in table`; the images before it are done.

For one keyword and one value, [hedit](task:hedit) is shorter.
