"""The files of tests/test_rskysub_iraf.py, written by harwood's Python and read by IRAF too:
seven exposures of a field that moves on a sky that brightens, and masks of its stars."""

from pathlib import Path

import numpy as np
from astropy.io import fits

STARS = ((8, 7, 900), (22, 12, 3000), (15, 24, 400), (30, 27, 1500))
MOVES = ((0, 0), (4, 1), (-3, 3), (2, -4), (-4, -2), (5, 4), (0, 5))


def write(folder: Path) -> None:
    from harwood.core import plio

    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261230)
    y, x = np.mgrid[1:33, 1:41]
    for k, (dx, dy) in enumerate(MOVES, start=1):
        level = 500 + 35 * k + (k % 3) * 11
        sky = level * (1 + 0.002 * x - 0.001 * y) + rng.normal(0, 6, x.shape)
        mask = np.zeros(x.shape, int)
        for xc, yc, peak in STARS:
            r2 = (x - xc - dx) ** 2 + (y - yc - dy) ** 2
            sky = sky + peak * np.exp(-r2 / 4)
            mask[r2 < 16] = 1
        mask[14:17, 34:38] = 1                      # bad in all: a hole in the sky
        for name, data in ((f"a{k}", sky.astype("f4")), (f"s{k}", np.round(sky).astype("i2"))):
            hdu = fits.PrimaryHDU(data)
            hdu.header["OBJECT"] = name
            hdu.header["FAC"] = round(1000 / level, 5)
            hdu.header["BPM"] = f"m{k}.pl"
            hdu.writeto(folder / f"{name}.fits", overwrite=True)
        plio.write(folder / f"m{k}.pl", plio.from_array(mask))
        plio.write(folder / f"g{k}.pl", plio.from_array(1 - mask))
    (folder / "facs.txt").write_text("".join(f"{1.8 - 0.1 * k:.2f}\n" for k in range(7)))


if __name__ == "__main__":
    import sys

    write(Path(sys.argv[1]))
