"""The images of the imred.generic gabarito: python ge_inputs.py <folder> (harwood's venv).

quartz: 120 x 44, a lamp of some 1000 counts with bad pixels, in real, and quartzs in 16
bits; line: one line of it; dips: a lamp whose fit goes below 0 where no pixel does; dark:
600 s, real, and darks in 16 bits; a1 to a4: 60, 300, 37.5 and 600 s; s1, s2 and u1: 45 and
200 s in 16 bits with and without sign; none: without an exposure time; zero: with one of 0."""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits


def write(where: Path) -> None:
    where.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(21)

    def put(name, data, kind=np.float32, **cards):
        hdu = fits.PrimaryHDU(np.asarray(data, kind))
        hdu.header["OBJECT"] = name
        for key, value in cards.items():
            hdu.header[key] = value
        hdu.writeto(where / f"{name}.fits", overwrite=True)

    y, x = np.indices((44, 120)) + 1.0
    lamp = 1000 + 250 * np.sin(x / 25) + 4 * y + rng.normal(0, 12, x.shape)
    lamp[7, 30:33] = 20
    lamp[20, 60] = 9000
    lamp[41] *= 0.5
    put("quartz", lamp)
    put("quartzs", np.round(lamp), np.int16)
    put("line", lamp[12])
    t = np.linspace(-1, 1, 120)
    put("dips", np.stack([np.where(np.abs(t) < k, 0.5, 900.0 * (np.abs(t) - k))
                          for k in (0.4, 0.5, 0.6, 0.7)]) + 0.25)
    dark = 40 + rng.normal(0, 3, (30, 25))
    dark[10, 10] = 9000
    put("dark", dark, EXPTIME=600.0)
    put("darks", np.round(dark), np.int16, EXPTIME=600.0)
    for name, time in {"a1": 60.0, "a2": 300.0, "a3": 37.5, "a4": 600.0, "zero": 0.0}.items():
        put(name, 500 + dark * time / 600 + rng.normal(0, 5, dark.shape), EXPTIME=time)
    put("none", 500 + dark)
    for name, time in {"s1": 45.0, "s2": 200.0}.items():
        put(name, np.round(500 + dark * time / 600), np.int16, EXPTIME=time)
    put("u1", np.round(40000 + dark), np.uint16, EXPTIME=200.0)


if __name__ == "__main__":
    write(Path(sys.argv[1]))
