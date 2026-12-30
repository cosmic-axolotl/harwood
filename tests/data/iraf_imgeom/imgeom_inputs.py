"""The images of the imgeom sessions: numbers with no symmetry, and a world system."""

from pathlib import Path

import numpy as np

WCS2 = {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 12.25, "CRPIX2": 9.5,
        "CRVAL1": 150.125, "CRVAL2": -30.5, "CD1_1": -1.5e-4, "CD1_2": 2.0e-6,
        "CD2_1": 1.0e-6, "CD2_2": 1.5e-4}


def field(ny=31, nx=43):
    y, x = np.mgrid[0:ny, 0:nx]
    noise = np.random.default_rng(7).normal(0.0, 4.0, (ny, nx))
    stars = sum(a * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / 5.0)
                for a, x0, y0 in ((900, 11.3, 8.6), (400, 30.2, 21.7), (650, 2.1, 28.4)))
    return (100 + 0.7 * x - 0.4 * y + noise + stars).astype("f4")


def write(folder):
    from astropy.io import fits

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = field()
    cube = np.stack([field() * (k + 1) + 3 * k for k in range(5)]).astype("f4")
    images = {"real": data, "short": np.round(data - 150).astype("i2"),
              "ushort": np.round(data * 40).astype("u2"),
              "int": np.round(data * 5000.0).astype("i4"), "double": data.astype("f8") / 3,
              "cube": cube, "line": data[8], "wide": np.tile(data, (2, 1))}
    for name, pixels in images.items():
        hdu = fits.PrimaryHDU(pixels)
        if pixels.ndim >= 2:
            hdu.header.update(WCS2)
        if pixels.ndim == 3:
            hdu.header.update({"CTYPE3": "LINEAR", "CRPIX3": 2.0, "CRVAL3": 500.0,
                               "CD3_3": 1.25})
        if pixels.ndim == 1:
            hdu.header.update({"CTYPE1": "LINEAR", "CRPIX1": 1.0, "CRVAL1": 4000.0,
                               "CD1_1": 2.5})
        hdu.writeto(folder / f"{name}.fits", overwrite=True)


if __name__ == "__main__":
    import sys

    write(sys.argv[1])
