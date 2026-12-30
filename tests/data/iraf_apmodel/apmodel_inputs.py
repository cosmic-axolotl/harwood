"""The frames of the apextract model sessions, each with either dispersion axis."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from iraf_field import spectra_frame  # noqa: E402


def fibres():
    """A flat through five fibres: lamp colour, profiles, and pixels each with its own
    sensitivity."""
    rng = np.random.default_rng(17)
    y, x = np.mgrid[1:241, 1:91].astype(float)
    t = (y - 120) / 120
    image = np.full(x.shape, 12.0)
    for k, level in enumerate((900.0, 1300.0, 700.0, 25.0, 1100.0)):
        centre = 11.3 + 16.4 * k + 1.6 * t + 0.8 * t ** 2
        lamp = level * (1 + 0.5 * t - 0.4 * t ** 2)
        image += lamp * np.exp(-((x - centre) ** 2) / (2 * 2.1 ** 2))
    image *= 1 + rng.normal(0, 0.02, x.shape)
    return (image + rng.normal(0, 3.0, x.shape)).astype("f4")


def write(folder):
    from astropy.io import fits

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in (("star", spectra_frame()), ("fib", fibres())):
        for axis in (1, 2):
            header = fits.Header({"DISPAXIS": axis, "OBJECT": name, "CCDMEAN": 321.5,
                                  "GAIN": 2.0, "RDNOISE": 5.0})
            fits.writeto(folder / f"{name}{axis}.fits", data if axis == 2 else data.T, header,
                         overwrite=True)


if __name__ == "__main__":
    write(sys.argv[1])
