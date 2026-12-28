"""The images of the imedit gabarito: python ed_inputs.py <folder> (harwood's venv, for
astropy).

s, r, u, i, d: a field of 40 x 34 with a sloping sky, three stars, a hot pixel, a dead
column and a bad line, in 16 bits, real, unsigned, 32 bits and double; tiny, 9 x 8; line, a
spectrum; cube, 20 x 18 x 2; m.pl, a mask with regions of 1, 2 and 7, and mf.fits, the same
as an image; im and im2, images whose BPM names m.pl and mf.fits; none, one without BPM;
lost, one whose mask is not there."""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits


def field() -> np.ndarray:
    rng = np.random.default_rng(1226)
    y, x = np.indices((34, 40)) + 1.0
    data = 900 + 3.0 * x - 2.0 * y + rng.normal(0, 6, x.shape)
    for x0, y0, peak in ((12, 11, 4000), (28, 22, 1500), (37, 5, 2500)):
        data += peak * np.exp(-0.5 * ((x - x0) ** 2 + (y - y0) ** 2) / 1.2**2)
    data[24, 9] = 9000          # a hot pixel at (10, 25)
    data[:, 19] = 20            # a dead column, x = 20
    data[29, 4:30] = 3000       # a bad line, y = 30
    return data


def mask() -> np.ndarray:
    out = np.zeros((34, 40), np.int32)
    out[4:9, 5:12] = 1
    out[15:20, 20:24] = 2
    out[28, :] = 7
    return out


def write(where: Path) -> None:
    from harwood.core import plio

    where.mkdir(parents=True, exist_ok=True)

    def put(name, data, dtype=np.float32, **cards):
        hdu = fits.PrimaryHDU(np.asarray(data).astype(dtype))
        hdu.header["OBJECT"] = f"the {name}"
        for key, value in cards.items():
            hdu.header[key] = value
        hdu.writeto(where / f"{name}.fits", overwrite=True)

    data = field()
    put("s", np.round(data), np.int16, CRPIX1=3.0, CRVAL1=10.0, CD1_1=2.0, CD2_2=1.0)
    put("r", data)
    put("u", np.round(data * 6), np.uint16)
    put("i", np.round(data * 100), np.int32)
    put("d", data * 1.37, np.float64)
    put("tiny", data[:8, :9])
    put("line", data[12])
    put("cube", np.stack([data[:18, :20], data[10:28, 5:25]]))
    put("mf", mask(), np.int32)
    plio.write(where / "m.pl", mask(), title="a mask")
    put("im", data, BPM="m.pl")
    put("im2", data, BPM="mf.fits")
    put("none", data)
    put("lost", data, BPM="nowhere.pl")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
