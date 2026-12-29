Gives an echelle its wavelengths. You mark a few lines of the arc in some of the
orders, and one surface is fitted to all the orders together.

```console
$ harwood ecidentify arc.ec.fits --coordlist 'linelists$thar.dat'
```

## Why all the orders together

In an echelle, order × wavelength is nearly the same function of the pixel in every
order. So `ecidentify` fits order × wavelength as one surface, `--xorder` terms along the
pixels and `--yorder` across the orders. An order with two good lines, or none, takes its
wavelengths from its neighbours.

For that it has to know the real number of each order, and not only which aperture it is.
The fit finds it: it tries the offsets and keeps the one that makes the surface fit best,
and tells whether the orders grow or fall with the aperture. This needs lines marked in
**at least three orders**, well apart.

## How to do it

1. Put the cursor on a line you know and press `m`; type its wavelength. Mark two or
   three in this order.
2. Go to another order with `k` (next), `j` (previous) or `o` (a number), and mark there.
   Choose one near each end and one in the middle.
3. `f` fits. Look at the residuals: a wrong line stands far from the rest. `d` deletes
   it, `f` fits again, `q` goes back to the arc.
4. `l` takes from the line list every line the solution finds, in all the orders. Then
   `f` again, now with many lines, and raise the orders there if the residuals curve:
   `:xorder 3`, `:yorder 3`.
5. `q` leaves and asks whether to write.

The solution goes to `database/ec<image>`, in IRAF's format. [dispcor](task:dispcor) finds
it by the REFSPEC1 card, and [ecreidentify](task:ecreidentify) carries it to the other arcs.

The fit finds the true numbers only when the arc has many orders. With three or four, and
few lines, several offsets fit almost equally well: on IRAF's demonstration arc, drawn with
orders 113 to 111, both programs give 109 to 107 with the surface they start from. The wavelengths between the lines come out
right anyway; those of an order without lines may not. Check the numbers that `:show`
prints against the instrument's manual, once for each setup, and type the right offset with
`o` in the fit.

The shift keys `s`, `x` and `g` ask for a wavelength, and move every order by its share:
the shift is constant in order × wavelength.

`--gcommands` and `--answers` give the keys and the answers from files.

## With IRAF

Fourteen whole sessions on a ten-order thorium arc give what IRAF 2.18 prints and the
records it writes. What differs:

- `y` marks the peaks of an order. IRAF passes over a peak when any other order has a
  feature at the same pixel; here only the features of this order count.
- In the fit, IRAF's `:show` prints the high rejection limit where the number of rejected
  points goes. Here each is in its place.
