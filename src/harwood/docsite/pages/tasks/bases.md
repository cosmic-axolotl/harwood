An integer in decimal, hexadecimal, octal and binary, for reading flags and masks.

```example
title: A number in decimal
run: harwood bases 256
output: |
      dec    hex    octal   7654 3210 7654 3210
       256  0100x  000400b  0000 0001 0000 0000
```

```example
title: A number in hexadecimal
run: harwood bases 80x
output: |
     dec  hex  oct   7654 3210
     128  80x  200b  1000 0000
```

```example
title: A negative number
run: harwood bases -5
output: |
     dec  hex  oct   7654 3210 unsigned
      -5  FBx  373b  1111 1011  251
```

An `x` at the end is for hexadecimal, and a `b` for octal: `80x` is 128. `0x80`,
`0o200` and `0b10000000` are taken too.

- Under `unsigned` is what the bits of a negative number are without a sign.
- `ascii` is the character with that code, when there is one.
- As many bytes are shown as the number needs. `--nbyte 2` shows 16 bits.
- `--no-verbose` writes only the numbers.

To see which bits a pixel of a mask has, look at its value with [listpixels](task:listpixels) and
give it to `bases`: the bit on the right is worth 1, the next 2, then 4 and 8.

## Against IRAF

The same lines for numbers from 0 up. For negative ones, IRAF's binary digits are zeros in 32 bits,
and it shows some numbers in too few bytes: -200 as `38x`, which is 56.
