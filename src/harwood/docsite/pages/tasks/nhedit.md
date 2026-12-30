IRAF's `nhedit`: header keywords edited together with their comments, a new card put where it
belongs, a keyword renamed, and a whole list of edits run from one file. For a value alone,
over many images, [hedit](task:hedit) is shorter.

```example
title: Say what a keyword means
run: harwood nhedit obj001.fits --fields EXPTIME --comment "seconds, shutter open"
output: |
  obj001.fits,EXPTIME: 60.0 -> 60.0 / seconds, shutter open
  obj001.fits updated
```

```example
title: Add a keyword beside the one it goes with
run: harwood nhedit obj001.fits --fields DETECTOR --value T1KA --comment "the CCD" --add --after EXPTIME
output: |
  add obj001.fits,DETECTOR = T1KA / the CCD
```

```console
$ harwood nhedit '*.fits' --fields 'EXPTIME,AIR*'
$ harwood nhedit obj001.fits --fields EXPTIME --value '(EXPTIME / 1000.)' --comment seconds
$ harwood nhedit '*.fits' --fields FILTNAME --value FILTER --rename
$ harwood nhedit '*.fits' --fields TEMPKEY --delete
```

## The value and the comment

A `.` leaves a thing as it is, and it is what both have when they are not given: with no value
and no comment the field is only printed. `--comment ""` takes the comment away. A value in
parentheses is an expression over the header, as in [hedit](task:hedit), whose rules for what
is written are these too.

A comment that does not fit in the card is cut at its end, and a note says where.

## Lines without a value

With `--add`, four names of `--fields` are not keywords:

| `--fields` | adds |
|---|---|
| `history`, `comment` | a line of HISTORY or COMMENT |
| `add_blank` | a line with no keyword: a title for the cards after it |
| `add_textf` | the lines of the text file named in `--value`, as HISTORY |

A line longer than a card goes on in the next one. `--after` and `--before` say where the
cards go; without them, or when the header has no such keyword, they go to the end.

## Many edits at once

`--comfile` is a text file with an edit on each line: the field, the value and the comment, in
quotes when they have blanks, and then what `nhedit` would be told on the command line.

```console
$ cat night.cmd
# what the telescope left out
default_pars add+
add_blank "   DETECTOR" after=EXPTIME
OBSERVER  "A. Observer" "who was at the telescope"
GAIN      2.5 "e-/ADU"
RDNOISE   10  "electrons" after=GAIN
TEMPKEY   delete+
FILTNAME  FILTER rename+
$ harwood nhedit '*.fits' --comfile night.cmd --plan
$ harwood nhedit '*.fits' --comfile night.cmd
```

The switches are `add`, `addonly`, `delete`, `rename`, `update`, `verify` and `show`, with `+`
or `-`, or `=yes` and `=no`; `after=` and `before=` take a keyword. Three letters are enough.
`default_pars` sets the switches of the lines after it. A line that is not understood stops
the task, with its number, before any image is touched.

## Against IRAF

Seventy-nine edits run in IRAF 2.18 print the same lines and leave the same cards, but for
what IRAF gets wrong:

- after a `default_pars` that names no operation, IRAF skips every plain edit of the file and
  says nothing; harwood makes them;
- `--rename` to a name the header already has is refused, where IRAF leaves two cards with
  one name; and a name longer than eight characters is refused, not cut;
- the `.` that stands for "no comment given" is not written as the comment of a new card;
- a value that is not valid FITS without quotes is written with them.

`--verify` asks before each change, as IRAF does unless told not to. What a keyword said
before is kept in HISTORY.
