"""The night of the dofibers cases: python df_inputs.py <folder>.

Twelve fibres ten pixels apart, numbered 1 to 13 in `fibres.dat`: the 5th is broken. Beam 0
saw the sky, 1 the objects and 2 the arc lamp, also during the exposures. The dispersion runs
along the columns, 4400 to 6400 Angstroms. `flat` is a lamp in the dome, `twi` the twilight;
`arc1` and `arc2` helium-neon-argon, the second 0.6 pixels further on; `mov1` and `mov2` a lamp
with other lines; `obj1` and `obj2` the objects, moved 0.2 and 0.4 pixels."""

import sys
from pathlib import Path

import numpy as np

N, WIDTH, W0, DW = 500, 150, 4400.0, 4.0
NUMBERS = [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13]
BEAMS = {1: 2, 2: 0, 3: 1, 4: 1, 5: 1, 6: 0, 7: 1, 8: 1, 9: 0, 10: 1, 11: 1, 12: 0, 13: 2}
#: What each fibre lets through.
LET = {n: 0.8 + 0.4 * abs(np.sin(2.3 * n)) for n in range(1, 14)}
CARDS = {"flat": ("flat", "03:00:00", 20.0, 0.0), "twi": ("flat", "03:10:00", 30.0, 0.0),
         "arc1": ("comp", "05:00:00", 10.0, 0.0), "arc2": ("comp", "06:40:00", 10.0, 0.6),
         "mov1": ("comp", "05:02:00", 10.0, 0.0), "mov2": ("comp", "06:42:00", 10.0, 0.6),
         "obj1": ("object", "05:10:00", 600.0, 0.2),
         "obj2": ("object", "06:00:00", 900.0, 0.4)}
LINES = ((4471.477, 900), (4713.143, 500), (4764.865, 300), (4921.929, 700),
         (5015.675, 1500), (5047.738, 350), (5187.746, 400), (5400.562, 400),
         (5495.872, 350), (5852.488, 1100),
         (5875.618, 3000), (5944.834, 500), (6030.000, 420), (6074.338, 700), (6096.163, 600),
         (6143.062, 1300), (6217.281, 500), (6266.495, 800), (6304.789, 450), (6334.428, 1000),
         (6382.991, 1200))
OTHER = ((4550.0, 900), (4800.0, 700), (5100.0, 1200), (5350.0, 800), (5600.0, 900),
         (5800.0, 600), (6000.0, 1000), (6250.0, 800))
SKY = ((4650.0, 500), (4980.0, 300), (5577.3, 1500), (5890.0, 700), (6300.3, 900))


def pixel(wave):
    """Where a wavelength falls, from 0: not quite linear."""
    u = (np.asarray(wave, float) - W0) / DW
    return u + 3.0 * (u / N) * (1 - u / N)


def place(number, y):
    """A fibre's centre along the frame, numbered from the right."""
    return 140.0 - 10.0 * number + 1.5 * (y / N) ** 2


def lines(y, table, shift, number):
    out = np.zeros(N)
    for wave, height in table:
        at = pixel(wave) + shift + 0.05 * (number - 7)
        out += height * np.exp(-0.5 * ((y - at) / 1.5) ** 2)
    return out


def light(name, number, y):
    beam, shift = BEAMS[number], CARDS[name][3]
    if name == "flat":                      # the dome lights the fibres unevenly
        return 6000.0 * np.sin(0.5 + y / 250.0) * (1.0 + 0.02 * number)
    if name == "twi":
        return 3000.0 * (1.0 + 0.3 * np.cos(y / 60.0))
    if name.startswith("arc") or (beam == 2 and name.startswith("obj")):
        return 5.0 + lines(y, LINES, shift, number)
    if name.startswith("mov"):
        return 5.0 + lines(y, OTHER, shift, number)
    sky = 200.0 + lines(y, SKY, shift, number)
    if beam == 0:
        return sky
    return sky + (300.0 + 60.0 * number) * (1.0 + 0.3 * np.sin(y / 50.0 + number))


def frame(name):
    rng = np.random.default_rng(sum(map(ord, name)))
    y, x = np.arange(N, dtype=float), np.arange(WIDTH, dtype=float)
    out = np.full((N, WIDTH), 10.0)
    for number in NUMBERS:
        profile = np.exp(-0.5 * ((x[None, :] - place(number, y)[:, None]) / 1.4) ** 2)
        out += LET[number] * light(name, number, y)[:, None] * profile
    out = out + rng.normal(0.0, np.sqrt(out / 2.0 + 9.0))
    if name == "obj1":
        out[200, 70] += 9000.0              # a cosmic ray on fibre 7
    return out.astype(np.float32)


def write(folder: Path) -> None:
    from astropy.io import fits

    folder.mkdir(parents=True, exist_ok=True)
    for name, (kind, ut, seconds, _) in CARDS.items():
        hour = int(ut[:2]) + int(ut[3:5]) / 60
        star = (hour + 3.43) % 24
        header = fits.Header({
            "OBJECT": name, "IMAGETYP": kind, "DISPAXIS": 2, "CCDPROC": "done",
            "EXPTIME": seconds, "GAIN": 2.0, "RDNOISE": 6.0, "DATE-OBS": "1999-03-04",
            "UT": ut, "RA": "10:00:00", "DEC": "+20:00:00", "EPOCH": 2000.0,
            "ST": f"{int(star):02d}:{int(star % 1 * 60):02d}:00"})
        fits.writeto(folder / f"{name}.fits", frame(name), header, overwrite=True)
    (folder / "fibres.dat").write_text("".join(
        f"{n} {b} {('sky', 'galaxy', 'lamp')[b]} {n}\n" for n, b in BEAMS.items()),
        encoding="utf-8")
    (folder / "through.dat").write_text("".join(f"{n} {LET[n]:.4f}\n" for n in NUMBERS),
                                        encoding="utf-8")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
