"""The images of the colbias, linebias, lineclean and imsurfit gabarito:
python if_inputs.py <folder> (harwood's venv, for astropy).

over: a 16-bit frame of 80 x 60 with bias columns 65-80 that drift along the lines and bias
lines 51-60 that drift along the columns, two hot pixels among them; overr the same in
real; spec, a spectrum with spikes; cube, 40 x 6 x 3; surf, a tilted, curved background
with stars, noise and cosmic rays, 50 x 40; surfi the same in 16 bits."""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits


def write(where: Path) -> None:
    where.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2312)

    def put(name, data, dtype=np.float32, **cards):
        hdu = fits.PrimaryHDU(np.asarray(data).astype(dtype))
        hdu.header["OBJECT"] = f"the {name}"
        for key, value in cards.items():
            hdu.header[key] = value
        hdu.writeto(where / f"{name}.fits", overwrite=True)

    y, x = np.indices((60, 80)) + 1.0
    over = 400 + 12 * np.sin(y / 11.0) + 0.05 * x + rng.normal(0, 3, x.shape)
    over += np.where((x < 65) & (y < 51), 900 + 2 * x, 0)
    over[20, 70] += 800
    over[54, 30] += 600
    world = dict(CRPIX1=20.0, CRPIX2=30.0, CRVAL1=150.0, CRVAL2=2.0, CD1_1=-1e-4, CD2_2=1e-4,
                 CTYPE1="RA---TAN", CTYPE2="DEC--TAN")
    put("over", np.round(over), np.int16, **world)
    put("overr", over, **world)

    n = np.arange(200)
    spec = 1000 + 0.8 * n + 25 * np.sin(n / 15.0) + rng.normal(0, 3, 200)
    spec[[30, 31, 120, 121, 122, 170]] += [300, 250, -90, -150, -80, 60]
    put("spec", spec)
    k, j, i = np.indices((3, 6, 40)) + 1.0
    cube = 100 * k + 10 * j + 0.5 * i + rng.normal(0, 1, i.shape)
    cube[1, 3, 20] += 80
    cube[2, 5, 5] -= 60
    put("cube", cube)

    y, x = np.indices((40, 50)) + 1.0
    surf = 500 + 3 * x - 1.5 * y + 0.04 * (x - 25) ** 2 + 0.03 * x * y
    surf += rng.normal(0, 2, x.shape)
    for xc, yc, peak in ((12, 9, 900), (33, 28, 2500), (41, 8, 400)):
        surf += peak * np.exp(-0.5 * ((x - xc) ** 2 + (y - yc) ** 2) / 1.7**2)
    for line, col in ((4, 30), (22, 5), (22, 6), (35, 44), (36, 45)):
        surf[line, col] += 700
    put("surf", surf, **world)
    put("surfi", np.round(surf), np.int16)
    put("old", np.full((40, 50), 7.0))
    (where / "good.dat").write_text("1 20 15 40\n30 50 30 40\nnot a section\n45 60 1 12\n")
    (where / "whole.dat").write_text("1 50 1 40\n")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
