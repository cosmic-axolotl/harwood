"""Arcs at several focuses for tests/test_specfocus_iraf.py: harwood's and IRAF's."""

from pathlib import Path

import numpy as np
from astropy.io import fits


def write(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261230)
    lines = np.sort(rng.uniform(15, 385, 24))
    power = rng.uniform(200, 4000, 24)
    pix = np.arange(1, 401, dtype=float)
    for k, focus in enumerate((100, 150, 200, 250, 300, 350, 400), start=1):
        data = np.empty((60, 400))
        for row in range(60):
            place = lines + 0.9 * (row - 30) / 30
            width = np.hypot(1.2, (focus - 230 - 0.4 * row + 0.1 * (lines - 200)) / 60)
            data[row] = 100 + 0.05 * pix + (power / width * np.exp(
                -0.5 * ((pix[:, None] - place) / width) ** 2)).sum(1)
        data = (data + rng.normal(0, 3, data.shape)).astype("f4")
        for name, pixels, axis in ((f"a{k}", data, 1), (f"c{k}", data.T, 2)):
            hdu = fits.PrimaryHDU(pixels)
            hdu.header["DISPAXIS"] = axis
            hdu.header["SPFOCUS"] = float(focus)
            hdu.writeto(folder / f"{name}.fits", overwrite=True)
        hdu = fits.PrimaryHDU(data[28])
        hdu.header["SPFOCUS"] = float(focus)
        hdu.writeto(folder / f"o{k}.fits", overwrite=True)


if __name__ == "__main__":
    import sys

    write(Path(sys.argv[1]))
