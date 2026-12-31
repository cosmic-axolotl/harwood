Random numbers between 0 and 1, all being as likely.

```example
title: Three lines of two
run: harwood urand 3 2
output: |
    0.7087  0.425
    0.9906 0.5149
    0.4219 0.6486
```

```example
title: Up to 100, from another seed
run: harwood urand 2 3 --scale_factor 100 --seed 42
output: |
      10.3  32.45  59.46
      76.9  83.94  43.64
```

The first number is how many lines, and the second how many in each line.

- The same `--seed` always gives the same numbers. `--seed INDEF` takes it from the clock.
- `--ndigits` is how many digits each number has. Those with an exponent have fewer.

They are for trying a task on a list whose answer is known. For stars there is
[starlist](task:starlist), and for the noise of an image [mknoise](task:mknoise).

This is a generator of 1977, good enough for tests. For statistics that matter, use
`numpy.random`.

## Against IRAF

The same numbers.
