"""The images of the irred gabarito: python ir_inputs.py <folder> (harwood's venv, for
astropy).

n1 to n6: a dithered infrared sequence of 30 x 24 in 16 bits, a high sky that grows, a
star that moves, exposure times of 10 and 20 s; flat, its flat field (real) with a dead
corner; sky, a sky frame. r, d, i, u: one frame in real, double, 32-bit and unsigned; cube
of 12 x 10 x 3; spec, a line; tilt, a frame with a rotated world system and a physical one."""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits


def write(where: Path) -> None:
    where.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2412)

    def put(name, data, dtype=np.float32, **cards):
        hdu = fits.PrimaryHDU(np.asarray(data).astype(dtype))
        hdu.header["OBJECT"] = f"the {name}"
        for key, value in cards.items():
            hdu.header[key] = value
        hdu.writeto(where / f"{name}.fits", overwrite=True)

    y, x = np.indices((24, 30)) + 1.0
    flat = 1 + 0.004 * (x - 15) - 0.006 * (y - 12) + rng.normal(0, 0.01, x.shape)
    flat[0, 0] = 0.0
    flat[1, 0] = 0.02
    put("flat", flat)
    for k in range(6):
        time = 10.0 if k != 3 else 20.0
        frame = (3000 + 40 * k) * time / 10
        star = 5000 * np.exp(-0.5 * ((x - 5 - 4 * k) ** 2 + (y - 20 + 3 * k) ** 2) / 1.5**2)
        frame = (frame + star) * flat + rng.normal(0, 12, x.shape)
        put(f"n{k + 1}", np.round(frame), np.int16, EXPTIME=time)
    put("sky", 2950 * flat + rng.normal(0, 3, x.shape), EXPTIME=10.0)

    one = 20000 + 300 * x - 150 * y + rng.normal(0, 40, x.shape)
    put("r", one / 7.3)
    put("d", one * 1.37, np.float64)
    put("i", np.round(one * 9), np.int32)
    put("u", np.round(one * 2), np.uint16)
    k, j, i = np.indices((3, 10, 12)) + 1.0
    put("cube", np.round(1000 * k + 40 * j + i), np.int16, CRPIX3=1.0, CRVAL3=5.0, CD1_1=1.0,
        CD2_2=1.0, CD3_3=2.0)
    n = np.arange(90)
    put("spec", 500 + 3 * n + rng.normal(0, 4, 90), CRPIX1=1.0, CRVAL1=5000.0, CD1_1=2.5,
        CTYPE1="LINEAR")
    put("tilt", one, CRPIX1=20.0, CRPIX2=30.0, CRVAL1=150.0, CRVAL2=2.0,
        CD1_1=-1e-4, CD1_2=2e-5, CD2_1=3e-5, CD2_2=1e-4, CTYPE1="RA---TAN",
        CTYPE2="DEC--TAN", LTV1=-3.0, LTV2=4.0, LTM1_1=0.5, LTM2_2=1.0)


if __name__ == "__main__":
    write(Path(sys.argv[1]))
