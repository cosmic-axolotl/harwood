Sorts a night into lists, as IRAF's ccdgroups does: one file per group,
each holding the names of its images, ready to be given as an `@list`.

| `--group` | a group shares |
|---|---|
| `ccdtype` | the image type: `<root>zero`, `<root>flat`, `<root>object` |
| `subset` | the filter |
| `title` | the `OBJECT` |
| `date` | the date of observation, without the time |
| `position` | the pointing, within `--radius` arcseconds of the group's first image |

```example
title: The night, by image type
run: harwood ccdgroups 'bias00*.fits' 'flat00*.fits' 'obj00*.fits' night --group ccdtype
output: |
  -> nightobject
```

`nightobject` now lists the three object frames, and `harwood ccdproc
@nightobject ...` processes them. Groups by number (`night1`, `night2`, …)
are numbered in the order their first image is met.

```note
As in IRAF, the group files are appended to: an image not yet in a list is
added at its end. Unlike IRAF, a name the list already has is not added again --
run IRAF's twice and every image is listed, and combined, twice. harwood says
which it left out; delete the files to start over.
```
