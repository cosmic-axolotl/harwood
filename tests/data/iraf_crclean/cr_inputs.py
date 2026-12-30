"""The images for tests/test_crclean_iraf.py: python cr_inputs.py <folder> (harwood's)."""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits


def field(rng, nl, nc, sky=200.0, noise=6.0, hits=None):
    """A sky with stars, a thin filament and cosmic rays."""
    y, x = np.mgrid[:nl, :nc]
    data = np.full((nl, nc), sky) + 0.3 * x
    for _ in range(nl * nc // 500):
        cy, cx = rng.uniform(0, nl), rng.uniform(0, nc)
        data += rng.uniform(50, 3000) * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / 2.9)
    data += 60 * np.exp(-((y - 0.4 * x - 5) ** 2) / 0.8)
    data += rng.normal(0, noise, data.shape)
    for _ in range(hits or nl * nc // 90):
        cy, cx = rng.integers(0, nl), rng.integers(0, nc)
        for _ in range(rng.integers(1, 4)):
            data[min(cy, nl - 1), min(cx, nc - 1)] += rng.uniform(30, 900)
            cy, cx = cy + rng.integers(0, 2), cx + rng.integers(0, 2)
    for _ in range(4):
        data[rng.integers(0, nl), rng.integers(0, nc)] = 0.0
    return data


def write(where: Path) -> None:
    where.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(41)

    def put(name, data, **cards):
        hdu = fits.PrimaryHDU(data)
        hdu.header["OBJECT"] = f"image {name}"
        for key, value in cards.items():
            hdu.header[key] = value
        hdu.writeto(where / f"{name}.fits", overwrite=True)

    a = field(rng, 60, 70)
    put("a", a.astype(np.float32), CRM="oldmask")
    put("b", field(rng, 53, 78).astype(np.float32))
    put("s", np.rint(field(rng, 60, 70)).astype(np.int16))
    put("d", field(rng, 60, 70))
    # as wide as three squares, and high enough to be read in two pieces of its lines
    put("sq", field(rng, 50, 75).astype(np.float32))
    put("small", field(rng, 20, 22).astype(np.float32))
    for k in range(4):
        put(f"e{k + 1}", (a * (1 + 0.1 * k) + rng.normal(0, 5, a.shape)
                          + (rng.random(a.shape) < 0.01) * 500).astype(np.float32),
            GAIN=2.0, RDNOISE=8.0)
    mask = np.zeros((60, 70), np.int16)
    mask[rng.integers(0, 60, 60), rng.integers(0, 70, 60)] = 1
    mask[10:32, 20:60] |= (rng.random((22, 40)) < 0.93).astype(np.int16)
    mask[40, 5:15] = 3
    put("oldmask", mask)
    values = np.zeros((25, 30), np.int16)
    values[5, 5], values[5, 8], values[0, 0], values[24, 29] = 1, 2, 3, 4
    values[12:14, 10:13], values[20, 3:28:4], values[13, 14] = 5, 1, 7
    put("grow", values)
    put("flat", values[4:6])
    put("line", values[20])
    # over 500 000 pixels, which IRAF reads in pieces
    big = np.random.default_rng(43)
    put("big", (200 + big.normal(0, 6, (700, 800))
                + (big.random((700, 800)) < 0.002) * 300).astype(np.float32))


if __name__ == "__main__":
    write(Path(sys.argv[1]))
