"""The nights of the dohydra, doargus and do3fiber cases: python hy_inputs.py <folder>, which
gets a folder for each task. They are the dofibers night (tests/data/iraf_dofibers) through
other fibres:

dohydra    the same twelve, their names also in obj1's header (SLFIBn), and arcs that light
           only some of them: `part1` with `part2`, and `part3` with `part4`
doargus    twelve, eight pixels apart, the even ones on the sky
do3fiber   three, a star's between two of the lamp, which fall elsewhere in each object"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
#: The fibres dark in each of the arcs that light only some.
DARK = {"part1": {2, 4, 7, 8, 9}, "part2": {1, 3, 6, 10, 11, 12, 13}, "part3": {2, 4, 12},
        "part4": {1, 3, 6, 7, 8, 9, 10, 11, 13}}
#: How far across the frame the coude's spectra moved.
MOVED = {"obj1": 0.6, "obj2": -0.8}


def night():
    spec = importlib.util.spec_from_file_location(
        "hydra_night", HERE.parent / "iraf_dofibers" / "df_inputs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hydra(folder: Path) -> None:
    from astropy.io import fits

    made = night()
    for name, like in (("part1", "arc1"), ("part2", "arc1"), ("part3", "arc2"),
                       ("part4", "arc2")):
        made.CARDS[name] = made.CARDS[like]
    light = made.light

    def some(name, number, y):
        if name not in DARK:
            return light(name, number, y)
        return np.zeros(len(y)) if number in DARK[name] else \
            1.5 * light("arc1" if name < "part3" else "arc2", number, y)

    made.light = some
    made.write(folder)
    with fits.open(folder / "obj1.fits", mode="update") as hdul:
        for n, beam in made.BEAMS.items():
            where = f"12:3{n % 10}:01.50 +0{n % 10}:20:30.0"
            hdul[0].header[f"SLFIB{n}"] = f"{n} {beam} {where} g{n}"


def argus(folder: Path) -> None:
    made = night()
    made.NUMBERS = list(range(1, 13))
    made.BEAMS = {n: n % 2 for n in made.NUMBERS}
    made.place = lambda number, y: 120.0 - 8.0 * number + 1.5 * (y / made.N) ** 2
    made.write(folder)


def coude(folder: Path) -> None:
    made = night()
    made.NUMBERS, made.BEAMS, made.WIDTH = [1, 2, 3], {1: 2, 2: 1, 3: 2}, 72
    moved = [0.0]
    made.place = lambda number, y: 8.0 + 11.0 * number + 1.5 * (y / made.N) ** 2 + moved[0]
    frame = made.frame

    def shifted(name):
        moved[0] = MOVED.get(name, 0.0)
        out = frame(name)
        if name == "obj1":
            out[200, 31] += 9000.0          # a cosmic ray on the star
        return out

    made.frame = shifted
    made.write(folder)


NIGHTS = {"dohydra": hydra, "doargus": argus, "do3fiber": coude}


def write(folder: Path) -> None:
    for task, make in NIGHTS.items():
        make(folder / task)


if __name__ == "__main__":
    write(Path(sys.argv[1]))
