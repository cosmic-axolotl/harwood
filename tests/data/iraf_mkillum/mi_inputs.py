"""The frames of the sessions, in harwood's python: python mi_inputs.py <folder>"""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

NY, NX = 41, 52


def write(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12)
    y, x = np.mgrid[1:NY + 1, 1:NX + 1]
    pixels = rng.normal(1.0, 0.01, (NY, NX))
    sky = 800.0 * (1 + 0.1 * (x / NX - 0.5) - 0.15 * (y / NY - 0.5) ** 2)
    lamp = 20000.0 * (1 - 0.2 * (x / NX - 0.5) ** 2 + 0.1 * (y / NY - 0.5))
    stars = sum(peak * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 4.5)
                for cx, cy, peak in ((12, 3, 4000), (30, 20, 9000), (44, 33, 500)))
    fringes = 25.0 * np.sin((x + 0.4 * y) / 1.7)

    def put(name, data, kind, **cards):
        header = fits.Header()
        header["OBJECT"], header["IMAGETYP"], header["FILTER"] = name, kind, "V"
        header["EXPTIME"] = 300.0
        header.update(cards)
        fits.writeto(folder / f"{name}.fits", np.round(data, 2).astype("f4"), header,
                     overwrite=True)

    def raw(data):
        """With a strip of overscan and three lines more."""
        out = np.zeros((NY + 3, NX + 8)) + 300.0
        out[:NY, :NX] += data + 5.0
        return out + rng.normal(0, 1.5, out.shape)

    noise = rng.normal(0, 1, (NY, NX))
    done = "Dec 30  9:00 done"
    put("sky", sky + stars + noise * np.sqrt(sky), "object", FLATCOR=done)
    put("fringes", sky + fringes + noise * 3, "object", FLATCOR=done)
    put("flat", lamp * pixels, "flat", TRIM=done, OVERSCAN=done, ZEROCOR=done)
    put("meanflat", lamp * pixels, "flat", TRIM=done, OVERSCAN=done, ZEROCOR=done,
        CCDMEAN=19692.45)
    dark = (lamp * pixels) * (x > 25)
    put("dark", dark, "flat")
    put("rawsky", raw((sky + stars) * pixels * lamp / lamp.mean()), "object")
    put("rawflat", raw(lamp * pixels), "flat")
    put("zero", 5.0 + rng.normal(0, 0.3, (NY, NX)), "zero", TRIM=done,
        OVERSCAN=done)


if __name__ == "__main__":
    write(sys.argv[1])
