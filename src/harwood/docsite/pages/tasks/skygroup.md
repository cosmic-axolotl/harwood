Divides a list of coordinates into groups of what is close on the sky. With the
exposures of a night, each group is the exposures of one field.

```console
$ harwood hselect 'n*.fits' '$I,RA,DEC' > night.txt
$ awk '{print $2, $3, $1}' night.txt > night.lis
$ harwood skygroup night.lis field --sep 120 --no-keepcoords
$ harwood imcombine @field_001 field1.fits
```

Each line of the input has a right ascension, a declination and anything else,
such as the image's name. The output is a file for each group, `field_001`,
`field_002`..., and `field` itself, with the list of them. `--extn .lis` ends the
names in `.lis`. The groups, and what is in them, go in the order of right
ascension. With `--no-keepcoords` only what follows the coordinates is written,
which is what `@field_001` needs.

A point is in a group if it is within `--sep` arcseconds of **any** other in it. A
row of fields that touch is then one group, wider than `--sep`.

Files of an earlier run with the same name stop the task: a leftover `field_007`
would look like one of the new ones.

## With IRAF

The groups are IRAF 2.18's where its script finds them. It does not always:

- a field at 0h is divided in two, and some lines are in both;
- fields in rows of nearly the same right ascension are divided whenever the row
  changes from one line to the next, down to groups of one.

Here both are whole.
