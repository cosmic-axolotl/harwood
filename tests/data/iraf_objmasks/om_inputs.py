"""The images of the objmasks gabarito: python om_inputs.py <folder> (harwood's venv).

stars: 300 x 260 with a tilted sky of noise 7, some 90 stars, four holes and a trail;
short: the same in 16 bits; galaxy: with one that fills a third of it; wide and tall: 310
x 105 and 105 x 310; small: 90 x 80; cut: a piece of stars that says so in LTV; bad.pl:
two bad columns, a line and a block; expo: an exposure of 1, 2 and 4; insky and insig:
maps of 3 x 3."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

from harwood.core import plio

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("objmasks_cases", HERE / "om_cases.py")
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)


def _field(seed: int, nx: int, ny: int, stars: int, galaxy: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.indices((ny, nx)) + 1.0
    data = 500 + 0.04 * x - 0.03 * y + rng.normal(0, 7, x.shape)
    for _ in range(stars):
        sx, sy = rng.uniform(1, nx), rng.uniform(1, ny)
        data += 10 ** rng.uniform(1.2, 3.6) / (1 + ((x - sx) ** 2 + (y - sy) ** 2) / 5) ** 2.5
    for k in range(4 if stars else 0):
        sx, sy = nx * (k + 0.5) / 4, ny * 0.7
        data -= 70 / (1 + ((x - sx) ** 2 + (y - sy) ** 2) / 9) ** 2.5
    if nx >= 200:   # a trail one pixel wide, and two arms that meet at a point
        k = np.arange(20)
        data[30 + k // 4, 100 + k] += 60
        for i in range(12):
            data[60 + i, [40 + i, 64 - i]] += 90
    if galaxy:
        r = np.hypot((x - nx * 0.6) / 1.4, y - ny * 0.45)
        data += 900 * np.exp(-r / galaxy)
    return data


def write(where: Path) -> None:
    where.mkdir(parents=True, exist_ok=True)

    def put(name, data, kind=np.float32, **cards):
        hdu = fits.PrimaryHDU(np.asarray(data, kind))
        hdu.header["OBJECT"] = f"field {name}"
        for key, value in cards.items():
            hdu.header[key] = value
        hdu.writeto(where / f"{name}.fits", overwrite=True)

    stars = _field(11, 300, 260, 90)
    put("stars", stars)
    put("short", np.round(stars), np.int16)
    put("galaxy", _field(12, 300, 260, 30, 14.0))
    put("wide", _field(13, 310, 105, 40))
    put("tall", _field(14, 105, 310, 40))
    put("small", _field(15, 90, 80, 10))
    put("cut", stars[30:240, 50:270], LTV1=-50.0, LTV2=-30.0, LTM1_1=1.0, LTM2_2=1.0)
    expo = np.ones(stars.shape)
    expo[:, 100:] = 2
    expo[130:, 200:] = 4
    put("expo", expo)
    rng = np.random.default_rng(5)
    layout = dict(LTM1_1=0.01, LTM2_2=0.0115, LTV1=0.5, LTV2=0.5)
    put("insky", 500 + rng.normal(0, 4, (3, 3)), **layout)
    put("insig", 7 + rng.uniform(0, 1, (3, 3)), **layout)
    bad = np.zeros(stars.shape, np.int64)
    bad[:, 150:152] = 2
    bad[88] = 14
    bad[180:195, 20:40] = 5
    plio.write(where / "bad.pl", bad)
    for name, text in cases.LISTS.items():
        (where / name).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
