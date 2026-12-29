"""The night of the doslit cases: python ds_inputs.py <folder>.

Long-slit frames with the dispersion along the columns, 4400 to 6400 Angstroms: `star1` and
`star2`; `std`, a standard (hz44); `arc1` and `arc2`, helium-neon-argon taken before and
after, the second 0.8 pixels further on. `plain` is star1 without the times and the
coordinates."""

import sys
from pathlib import Path

import numpy as np

N, WIDTH, W0, DW = 500, 80, 4400.0, 4.0
CARDS = {"star1": ("object", "05:10:00", 600.0), "star2": ("object", "06:20:00", 900.0),
         "std": ("object", "05:40:00", 60.0), "arc1": ("comp", "05:00:00", 10.0),
         "arc2": ("comp", "06:40:00", 10.0), "plain": ("object", "", 600.0)}
#: Lines of linelists$idhenear.dat, and how bright.
LINES = ((4471.477, 900), (4713.143, 500), (4764.865, 300), (4921.929, 700), (5015.675, 1500),
         (5047.738, 350), (5187.746, 260), (5400.562, 400), (5495.872, 280), (5852.488, 1100),
         (5875.618, 3000), (5944.834, 500), (6030.000, 420), (6074.338, 700), (6096.163, 600),
         (6143.062, 1300), (6217.281, 500), (6266.495, 800), (6304.789, 450), (6334.428, 1000),
         (6382.991, 1200))


def pixel(wave):
    """Where a wavelength falls, from 0: not quite linear."""
    u = (np.asarray(wave, float) - W0) / DW
    return u + 3.0 * (u / N) * (1 - u / N)


def frame(name):
    rng = np.random.default_rng(sum(map(ord, name)))
    y, x = np.mgrid[0:N, 0:WIDTH].astype(float)
    if name.startswith("arc"):
        out = np.full((N, WIDTH), 20.0)
        shift = 0.8 if name == "arc2" else 0.0
        for wave, height in LINES:
            at = pixel(wave) + shift + 0.004 * (x - 40)
            out += height * np.exp(-0.5 * ((y - at) / 1.5) ** 2)
    else:
        centre = {"star1": 38.0, "star2": 42.0, "std": 40.0, "plain": 38.0}[name] + 0.004 * y
        level = {"star1": 900.0, "star2": 700.0, "std": 5000.0, "plain": 900.0}[name]
        light = level * (1.0 + 0.4 * np.sin(y / 90.0))
        for wave in (4861.3, 5890.0):
            light = light * (1 - 0.5 * np.exp(-0.5 * ((y - pixel(wave)) / 2.5) ** 2))
        sky = 60.0 + 500.0 * np.exp(-0.5 * ((y - pixel(5577.3)) / 1.5) ** 2)
        out = sky + light * np.exp(-0.5 * ((x - centre) / 1.7) ** 2)
    return (out + rng.normal(0.0, np.sqrt(out / 2.0 + 9.0))).astype(np.float32)


def write(folder: Path) -> None:
    from astropy.io import fits

    folder.mkdir(parents=True, exist_ok=True)
    for name, (kind, ut, seconds) in CARDS.items():
        header = fits.Header({"OBJECT": name, "IMAGETYP": kind, "DISPAXIS": 2,
                              "CCDPROC": "done", "EXPTIME": seconds, "GAIN": 2.0,
                              "RDNOISE": 6.0})
        if ut:
            hour = int(ut[:2]) + int(ut[3:5]) / 60
            header["DATE-OBS"], header["UT"] = "1999-03-04", ut
            header["RA"], header["DEC"], header["EPOCH"] = "10:00:00", "+20:00:00", 2000.0
            star = (hour + 3.43) % 24
            header["ST"] = f"{int(star):02d}:{int(star % 1 * 60):02d}:00"
        fits.writeto(folder / f"{name}.fits", frame(name), header, overwrite=True)


if __name__ == "__main__":
    write(Path(sys.argv[1]))
