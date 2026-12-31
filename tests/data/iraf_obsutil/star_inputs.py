"""Stars at several focuses for tests/test_starfocus_iraf.py: harwood's and IRAF's."""

from pathlib import Path

import numpy as np
from astropy.io import fits

#: x, y, flux of the field's stars.
STARS = [(41.3, 38.7, 60000), (150.8, 45.2, 24000), (98.1, 90.6, 90000), (45.5, 140.2, 15000),
         (160.4, 139.9, 38000), (103.7, 152.3, 9000)]
FOCUS = (3000, 3050, 3100, 3150, 3200, 3250, 3300)


def star(shape, x, y, flux, sigma, ratio=1.0, angle=0.0, beta=None):
    """A star integrated over the pixels, by 5 x 5 points in each."""
    offsets = (np.arange(5) - 2) / 5
    ys, xs = np.mgrid[1:shape[0] + 1, 1:shape[1] + 1].astype(float)
    out = np.zeros(shape)
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    for oy in offsets:
        for ox in offsets:
            dx, dy = xs + ox - x, ys + oy - y
            u, v = (dx * c + dy * s) / sigma, (dy * c - dx * s) / (sigma * ratio)
            r2 = u * u + v * v
            out += np.exp(-r2 / 2) if beta is None else (1 + r2 / (2 * beta)) ** -beta
    return flux * out / out.sum()


def _write(path, data, kind="f4", **cards):
    hdu = fits.PrimaryHDU(data.astype(kind) if kind == "f4" else np.rint(data).astype(kind))
    for key, value in cards.items():
        hdu.header[key] = value
    hdu.writeto(path, overwrite=True)


def write(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261231)
    for k, focus in enumerate(FOCUS, start=1):
        data = np.full((180, 200), 200.0)
        for x, y, flux in STARS:
            best = 3140 + 0.25 * (x - 100) - 0.15 * (y - 90)
            data += star(data.shape, x, y, flux, np.hypot(1.3, (focus - best) / 45),
                         0.9 if focus < best else 0.8, 0 if focus < best else 90)
        data += rng.normal(0, 4, data.shape)
        wcs = {"CTYPE1": "LINEAR", "CTYPE2": "LINEAR", "CRPIX1": 1.0, "CRPIX2": 1.0,
               "CRVAL1": 1001.0, "CRVAL2": 501.0, "CD1_1": 2.0, "CD2_2": 2.0, "CD1_2": 0.0,
               "CD2_1": 0.0, "LTM1_1": 1.0, "LTM2_2": 1.0}
        _write(folder / f"s{k}.fits", data, "i2", TELFOCUS=float(focus), **wcs)
        _write(folder / f"r{k}.fits", data, "f4", TELFOCUS=float(focus))
    # Seven exposures of two stars down the lines, the last after a double step.
    data = np.full((260, 120), 500.0)
    for x, y, flux in ((35.2, 240.4, 50000), (85.7, 236.1, 20000)):
        for k in range(7):
            data += star(data.shape, x + 0.2 * k, y - 25 * (k + (k == 6)), flux,
                         np.hypot(1.4, (k - 2.6) / 1.3))
    data += rng.normal(0, 5, data.shape)
    _write(folder / "m1.fits", data, "f4", NEXP=7, SHSTEP=25.0, FOC0=10.0, FOCSTEP=0.5)
    _write(folder / "m2.fits", data.T, "f4", NEXP=7, SHSTEP=25.0, FOC0=10.0, FOCSTEP=0.5)
    # Stars of several shapes, one of them saturated, one at the edge.
    data = np.full((150, 150), 100.0)
    for x, y, flux, ratio, angle, beta in (
            (30.4, 30.9, 80000, 1.0, 0, 3.0), (110.2, 35.5, 40000, 0.75, 30, 3.0),
            (70.9, 75.1, 300000, 0.9, 120, 3.0), (32.7, 118.8, 12000, 0.8, 75, 2.5),
            (118.3, 112.4, 25000, 0.95, 0, 2.5), (4.2, 74.6, 30000, 1.0, 0, 3.0)):
        data += star(data.shape, x, y, flux, 1.6, ratio, angle, beta)
    data = np.minimum(data + rng.normal(0, 3, data.shape), 12000)
    _write(folder / "p1.fits", data, "f4")
    data = np.full((101, 101), 50.0) + star((101, 101), 51.3, 50.8, 30000, 0.8)
    _write(folder / "n1.fits", data + rng.normal(0, 1, data.shape), "f4")
    data = np.full((101, 101), 50.0) + star((101, 101), 50.6, 51.1, 30000, 1.9)
    _write(folder / "n2.fits", data + rng.normal(0, 1, data.shape), "f4")


if __name__ == "__main__":
    import sys

    write(Path(sys.argv[1]))
