"""The images of tests/test_obsutil_iraf.py, and IRAF's too."""

from pathlib import Path

import numpy as np
from astropy.io import fits


def write(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261231)
    shape = (40, 50)
    images = {
        "s": rng.normal(20, 300, shape).round().astype("i2"),
        "s2": rng.integers(0, 2000, shape).astype("i2"),
        "u": rng.integers(0, 65536, shape).astype("u2"),
        "i": (rng.normal(0, 1, shape) * 1e6).astype("i4"),
        "odd": (2 * rng.integers(0, 4000, shape) + 1).astype("i2"),
        "f": rng.normal(20, 3, shape).astype("f4"),
        "line": rng.integers(0, 90, 60).astype("i2"),
        "cube": rng.integers(0, 90, (3, 8, 10)).astype("i2"),
    }
    # Two flats and two biases of 2.5 e/ADU and 6 e, in integers and in reals.
    gain, noise = 2.5, 6.0
    for name, level in (("fl1", 20000), ("fl2", 20400), ("ze1", 0), ("ze2", 0)):
        electrons = rng.poisson(level * gain, shape) if level else np.zeros(shape)
        data = 300 + (electrons + rng.normal(0, noise, shape)) / gain
        images[name] = np.round(data).astype("u2")
        images[f"r{name}"] = data.astype("f4")
    for name, data in images.items():
        fits.PrimaryHDU(data).writeto(folder / f"{name}.fits", overwrite=True)
    # Flats of a lamp of 800 ADU/s, with a shutter 0.12 s late.
    for k, seconds in enumerate((1.0, 2.0, 4.0, 8.0, 16.0, 20.0), start=1):
        level = 800 * (seconds + 0.12)
        hdu = fits.PrimaryHDU(rng.normal(level, np.sqrt(level / gain), shape).astype("f4"))
        hdu.header["EXPTIME"] = seconds
        hdu.header["DARKTIME"] = seconds + 0.5
        hdu.header["OVERSCAN"] = "Overscan section is [1:5,*] with mean=300"
        if k == 3:
            hdu.header["FLATCOR"] = "Flat field image is Flat"
        hdu.writeto(folder / f"t{k}.fits", overwrite=True)
        if k == 1:
            hdu.header["EXPTIME"] = 0.0
            hdu.writeto(folder / "t0.fits", overwrite=True)
            hdu.header["EXPTIME"] = 1.0
            del hdu.header["OVERSCAN"]
            hdu.writeto(folder / "tno.fits", overwrite=True)


if __name__ == "__main__":
    import sys

    write(Path(sys.argv[1]))
