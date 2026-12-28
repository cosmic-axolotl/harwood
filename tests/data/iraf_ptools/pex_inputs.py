"""pexamine's image: a star at each position of the catalogue mag, in whole counts, so that
it is the same on every machine; and the positions the image cursor of the cases names."""

from pathlib import Path

import numpy as np
from pex_cases import STARS


def positions(folder):
    from harwood.core import ptools

    rows = [r.split() for r in ptools.dump(ptools.read_lines(Path(folder) / "mag"),
                                           "xcenter,ycenter,mag")]
    return [(float(x), float(y), 99.0 if m == "INDEF" else float(m)) for x, y, m in rows]


def write(folder):
    from astropy.io import fits

    stars = positions(folder)
    y, x = np.mgrid[1:76, 1:331]
    image = 100.0 + (7 * x + 13 * y) % 11
    for x0, y0, mag in stars:
        if mag > 25:
            continue
        image += 10 ** (0.4 * (20.0 - mag)) * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / 4.5)
    fits.PrimaryHDU(np.round(image).astype(">i4")).writeto(Path(folder) / "stars.fits",
                                                           overwrite=True)


def cursor(folder, lines):
    stars = positions(folder)
    names = {}
    for k, index in STARS.items():
        names[k], names[k.replace("x", "y")] = stars[index][0] + 0.4, stars[index][1] - 0.3
    return [line.format(**{k: f"{v:.2f}" for k, v in names.items()}) for line in lines]
