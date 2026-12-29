"""The sessions ecidentify's gold holds: what each is run on, its keys and its answers.

A key is (x, key) or (x, y, key) with x a pixel -- or a wavelength, once there is a fit --
or a bare string; `M(ap, i)` marks line i of LINES[ap] and answers its wavelength."""

#: Bright lines of the artificial arc: (pixel, wavelength), by aperture; made by
#: ec_inputs.py from the grating it was drawn with.
import json
from pathlib import Path

_file = Path(__file__).resolve().parent / "lines.json"
LINES = {int(k): v for k, v in json.loads(_file.read_text(encoding="utf-8")).items()} \
    if _file.exists() else {}


def keys(*items, flip=False):
    """(cursor file, answers) of a session."""
    cursor, answers = [], []
    for item in items:
        if isinstance(item, str):
            item = (0, 0, item)
        if item[0] == "M":
            _, ap, i = item
            pix, wave = LINES[11 - ap if flip else ap][i]
            cursor.append(f"{pix:.2f} 0 1 m")
            answers.append(f"{wave}")
            continue
        if item[0] == "A":
            answers.append(item[1])
            continue
        x, y, key = item if len(item) == 3 else (item[0], 0, item[1])
        cursor.append(f"{x} {y} 1 {key}")
    return "\n".join(cursor) + "\n", "\n".join(answers) + "\n"


def go(ap):
    return ["o", ("A", str(ap))]


MARKS = [*go(1), ("M", 1, 0), ("M", 1, 1), *go(5), ("M", 5, 0), ("M", 5, 1), *go(10),
         ("M", 10, 0), ("M", 10, 1)]
SOLVED = [*MARKS, "f", "q", "l"]
YES = ("A", "yes")


def w(ap, i=0, off=0.0):
    return LINES[ap][i][1] + off if LINES else 0


def cases():
    return {
        "basic": ("arc1", {}, keys(*SOLVED, "f", "q", "q", YES)),
        "reversed": ("arcr", {}, keys(*SOLVED, "f", "q", "q", YES, flip=True)),
        "orders": ("arc1", {"function": "legendre", "xorder": 4, "yorder": 3},
                   keys(*SOLVED, "f", "q", "q", YES)),
        "good": ("arc1", {}, keys(*SOLVED, "f", ":xorder 4", ":yorder 3", "f", "q", "q",
                                  YES)),
        "reject": ("arc1", {"xorder": 3, "yorder": 3, "niterate": 5, "lowreject": 2.0,
                            "highreject": 2.5, "maxfeatures": 60},
                   keys(*SOLVED, "f", "q", ":features", "q", YES)),
        "fitkeys": ("arc1", {}, keys(
            *SOLVED, "f", ":xorder 4", ":yorder 3", "f", (120, 0.002, "d"), (300, 0, "d"),
            "f", (120, 0.002, "u"), "f", (200, 0, "c"), "x", "w", "y", "v",
            (w(5), 0, "c"), (w(5), 0, "d"), "f", "x", "o", "y", "p", (109, 200, "c"),
            "x", "z", "y", "r", "k", ":function leg", ":function", ":niterate 2",
            ":lowreject 2.5", ":highreject 2.5", "f", ":xorder", ":yorder", ":niterate",
            ":lowreject", ":highreject", ":nothing", "o", ("A", "106"), "o", ("A", "107"),
            "q", "q", YES)),
        "few": ("arc1", {}, keys(*go(1), ("M", 1, 0), ("M", 1, 1), "f", "l", *go(5),
                                 ("M", 5, 0), "f", *go(99), "p", "x", "n", "-", "q", YES)),
        "move": ("arc1", {}, keys(
            *SOLVED, "f", "q", *go(5), "n", "+", "n", "-", (w(5), "."), "j", "k", "k",
            "\\040", *go(5), (w(5, 1), "z"), "n", "p", (w(5), "c"), (w(5, 1, 0.1), "t"),
            (w(5, 1), "c"), (w(5), "u"), ("A", "5001.5"), "r", (w(5), "d"), "a",
            (0, "c"), "a", "r", "d", "q", YES)),
        "shift": ("arc1", {}, keys(
            *SOLVED, "f", "q", *go(5), "g", (w(5, 0, 0.1), "s"), ("A", str(w(5))), "g",
            "x", "g", *go(2), "x", "q", YES)),
        "peaks": ("arc1", {"maxfeatures": 20}, keys(*go(4), "y", ":features", "i", "y",
                                                    "a", "d", "q", YES)),
        "colon": ("arc1", {}, keys(
            *SOLVED, "f", "q", ":show", ":features", ":image", ":database", ":coordlist",
            ":match", ":maxfeatures", ":minsep", ":zwidth", ":labels", ":fwidth", ":ftype",
            ":cradius", ":threshold", ":match 0.05", ":maxfeatures 12", ":minsep 4",
            ":zwidth 5", ":labels user", ":fwidth 5", ":ftype abs", ":ftype em",
            ":cradius 4", ":threshold 50", ":match", ":maxfeatures", ":labels", ":m",
            ":write other", ":read other", "a", "d", ":read", ":read other", ":show",
            "q", YES)),
        "own": ("arcw", {}, keys(*go(5), (w(5), "m"), ("A", ""), (w(5, 1), "m"), ("A", ""),
                                 "l", *go(3), "f", "q", "q", YES)),
        "two": ("arc1,arc2", {"autowrite": True},
                keys(*SOLVED, "f", ":xorder 3", "f", "q", "q", "x", "f", "q", "q")),
        "no": ("arc1", {}, keys(*SOLVED, "q", ("A", "no"))),
    }


#: ecreidentify, from the record of `good`, by case
REID = {
    "zero": {"images": "arc2"},
    "indef": {"images": "arc2", "shift": "INDEF"},
    "given": {"images": "arc2", "shift": 45.0},
    "norefit": {"images": "arc2,arc1", "refit": False, "shift": "INDEF"},
    "strict": {"images": "arc2", "threshold": 2000.0, "cradius": 3.0},
}

#: dispcor of arc2 with the record of `good`, and with the reidentified one too
DISP = {
    "linear": ("arc1", {}),
    "nonlinear": ("arc1", {"linearize": False}),
    "log": ("arc1", {"log": True}),
    "grid": ("arc1", {"dw": 0.1, "flux": False}),
    "pair": ("arc1 0.25;arc2 0.75", {}),
}
