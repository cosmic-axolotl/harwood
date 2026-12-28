IRAF's `pdump`: fields of a photometry catalogue, a line per star. It looks at the file
and does what [txdump](task:txdump) does for a text catalogue and
[tbdump](task:tbdump) for a table.

```console
$ harwood pdump obj001.mag id,xcenter,ycenter,mag[1]
$ harwood pdump obj001.mag,obj002.mag id,mag --expr "mag[1] != INDEF"
```
