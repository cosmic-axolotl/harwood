IRAF's `txsort`: a text catalogue in the order of one field.

```console
$ harwood txsort obj001.mag mag[1]
$ harwood txsort obj001.mag mag[1] --no-ascend --output obj001.mag
```

IRAF writes over its input. Here the sorted catalogue goes to this run's directory,
and over the input only when `--output` names it. `INDEF` comes last, or first with
`--no-ascend`. On a field that is text IRAF loses stars with equal values; here all
of them stay, in the order they had.
