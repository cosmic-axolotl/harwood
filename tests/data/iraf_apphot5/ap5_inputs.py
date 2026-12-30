"""The images, lists and cursor files of the sessions: python ap5_inputs.py <dir>."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from iraf_field import CURSOR, field  # noqa: E402

STARS = CURSOR
#: The edges, a corner, and one off the image.
EDGE = [(41.0, 45.0), (3.0, 100.0), (198.5, 3.0), (110.4, 52.6), (300.0, 20.0), (1.0, 1.0)]
LISTS = {"stars.coo": STARS, "edge.coo": EDGE}

TEXT = {
    # convex, concave, edges along lines of pixels, a bow tie, an open vertex, comments
    "shapes.ver": """36.2 40.1
46.8 41.3
45.1 51.7
35.4 50.2
;
105 47
116 47
116 58
111 52
105 58
;
155.5 135.5
166.5 135.5
166.5 146.5
155.5 146.5
;
# two vertices are no polygon
10 10
20 20
;
54 145
67 157
54 157
67 145
;
125 95
136 95
136 100
131 100
131 106
125 106
;
""",
    "edges.ver": """-3 95
6 95
6 106
-3 106
;
194 -2
203 4
197 9
;
250 250
260 250
255 260
;
40.2 45.1
40.6 45.2
40.4 45.4
;
""",
    "one.ver": "-5 -5\n5 -5\n6 0\n5 5\n-5 5\n;\n",
    "two.ver": "-4 -4\n4 -4\n4 4\n-4 4\n;\n0 0\n8 1\n4 9\n;\n",
    "two.coo": "41 45\n110 53\n;\n161 141\n60 151\n;\n131 100\n",
}

SPACE = "\\040"
KEYS = {
    "fit.cur": [(41, 45, SPACE), (110, 53, "f"), (110, 53, SPACE), (0, 0, "n"),
                (0, 0, ":n 4"), (0, 0, ":function elgauss"), (131, 100, SPACE),
                (0, 0, ":box 7"), (131, 100, SPACE), (0, 0, "m"), (131, 100, SPACE),
                (0, 0, "l")],
    "wph.cur": [(41, 45, SPACE), (0, 0, ":weighting cone"), (41, 45, SPACE), (0, 0, "n"),
                (0, 0, ":apertures 4,6"), (110, 53, SPACE), (0, 0, "l")],
    "ply.cur": [(0, 0, "n"), (0, 0, "m"), (111, 52, SPACE), (112, 53, "o"),
                (160, 141, SPACE), (0, 0, "l")],
    "mark.cur": [(36, 40, "g"), (36.5, 40.25, SPACE), (46.5, 41, SPACE), (45, 51.75, SPACE),
                 (35, 50, SPACE), (0, 0, "q"), (41, 46, SPACE), (110, 53, SPACE),
                 (161, 141, "f"), (0, 0, "g"), (1, 1, SPACE), (9, 1, SPACE), (5, 8, SPACE),
                 (0, 0, "q"), (60, 151, SPACE), (131.123456, 100.5, SPACE)],
}


def write(folder, harwood=False):
    """What the sessions read. harwood does not take a list of coordinates that
    does not say where it counts from: its own say so, under the same names."""
    from astropy.io import fits

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = field()
    header = fits.Header({"EXPTIME": 30.0, "AIRMASS": 1.234, "FILTER": "V",
                          "TIME": "02:14:33"})
    fits.writeto(folder / "field.fits", data, header, overwrite=True)
    fits.writeto(folder / "dark.fits", (np.float32(12000.0) - data).astype("f4"), header,
                 overwrite=True)
    for name, stars in LISTS.items():
        if harwood:
            from astropy.table import Table

            from harwood.core import catalog

            catalog.write(Table({"x": [s[0] for s in stars], "y": [s[1] for s in stars]}),
                          folder / name)
            continue
        (folder / name).write_text("".join(f"{x} {y}\n" for x, y in stars), encoding="utf-8")
    for name, text in TEXT.items():
        (folder / name).write_text(text, encoding="utf-8")
    for name, keys in KEYS.items():
        (folder / name).write_text("".join(f"{x} {y} 1 {key}\n" for x, y, key in keys),
                                   encoding="utf-8")


if __name__ == "__main__":
    write(sys.argv[1])
