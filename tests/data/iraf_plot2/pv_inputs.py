"""The inputs of plot's gabarito, on top of iraf_graph's: python pv_inputs.py <folder>
(harwood's venv). An image of integers, a constant one, a star off the pixels' centres, and
a field of vectors that goes round, one of its parts in integers too."""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "iraf_graph"))
from gr_inputs import write as graphs  # noqa: E402


def write(where: Path) -> None:
    graphs(where)
    rng = np.random.default_rng(5)

    def image(name, data, title=""):
        hdu = fits.PrimaryHDU(data)
        if title:
            hdu.header["OBJECT"] = title
        hdu.writeto(where / name, overwrite=True)

    image("counts.fits", rng.poisson(100, (40, 60)).astype(np.int16), "counts")
    image("flat0.fits", np.full((5, 6), 7, np.float32), "one value")
    yy, xx = np.mgrid[1:34, 1:42]
    r2 = (xx - 20.37) ** 2 + ((yy - 16.71) / 1.1) ** 2
    image("star.fits", (50 + 3000 * np.exp(-0.5 * r2 / 1.9 ** 2)
                        + rng.normal(0, 3, xx.shape)).astype(np.float32), "a star")
    yy, xx = np.mgrid[1:11, 1:13]
    u = (-(yy - 5.2) * np.exp(-((xx - 6) ** 2 + (yy - 5) ** 2) / 30) * 12).astype(np.float32)
    v = ((xx - 6.1) * np.exp(-((xx - 6) ** 2 + (yy - 5) ** 2) / 30) * 12).astype(np.float32)
    image("u.fits", u, "a whirl")
    image("v.fits", v)
    image("ushort.fits", np.rint(u).astype(np.int16), "in integers")
    image("zero.fits", np.zeros((6, 6), np.float32), "nothing")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
