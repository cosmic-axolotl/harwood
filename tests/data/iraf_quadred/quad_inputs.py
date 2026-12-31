"""Frames read out by several amplifiers, for run.py (IRAF) and test_quadred_iraf.py."""

import numpy as np
from astropy.io import fits

NX, NY = 40, 30          # what one amplifier reads: 2 prescan, 32 of data, 6 of overscan
GAIN = {"11": 1.1, "12": 1.5, "21": 2.0, "22": 2.4}
BIAS = {"11": 1000, "12": 1040, "21": 980, "22": 1100}


def _sec(x1, x2, y1, y2):
    return f"[{x1}:{x2},{y1}:{y2}]"


def pixels(amps, level, rng, pre=2, flat=None):
    """The frame as the amplifiers leave it, side by side: left ones with the overscan to
    the right, right ones the other way."""
    rows = []
    for y in range(1, amps[0] + 1):
        row = []
        for x in range(1, amps[1] + 1):
            name = f"{y}{x}"
            ramp = np.linspace(0, 6 * y, NY)[:, None]
            part = BIAS[name] + ramp + rng.normal(0, 4, (NY, NX))
            j, i = np.mgrid[0:NY, 0:NX - 8 + (2 - pre)]
            light = np.full(i.shape, float(level))
            if level:
                light *= 1 + 0.002 * (i - 16) + 0.001 * (j - 15) * y
                light = rng.poisson(np.maximum(light, 0) * GAIN[name]) / GAIN[name]
            first = pre if x == 1 else NX - pre - light.shape[1]
            part[:, first:first + light.shape[1]] += light
            row.append(part)
        rows.append(np.hstack(row))
    return np.vstack(rows)


def arcon(amps):
    """The header CTIO's Arcon writes: sections for every amplifier."""
    cards = {"HDR_REV": "1.000   09Mar94", "NAMPSYX": f"{amps[0]} {amps[1]}",
             "AMPLIST": " ".join(f"{y}{x}" for y in range(1, amps[0] + 1)
                                 for x in range(1, amps[1] + 1))}
    for y in range(1, amps[0] + 1):
        for x in range(1, amps[1] + 1):
            ox, oy = (x - 1) * NX, (y - 1) * NY
            name = f"{y}{x}"
            left = x == 1
            data = (3, 34) if left else (7, 38)
            bias = (36, 40) if left else (1, 5)
            trim = (data[0] + 2, data[1]) if left else (data[0], data[1] - 2)
            top = (1 + 3 * (y == 1), NY - 2 * (y == amps[0]))
            cards["ASEC" + name] = _sec(ox + 1, ox + NX, oy + 1, oy + NY)
            cards["DSEC" + name] = _sec(ox + data[0], ox + data[1], oy + 1, oy + NY)
            cards["TSEC" + name] = _sec(ox + trim[0], ox + trim[1], oy + top[0], oy + top[1])
            cards["BSEC" + name] = _sec(ox + bias[0], ox + bias[1], oy + 1, oy + NY)
            cards["CSEC" + name] = _sec((x - 1) * 32 + 1, x * 32, oy + 1, oy + NY)
    return cards


def old(amps, whole=False):
    """The header before it: the sections of the frame, as if one amplifier read it all."""
    nx, ny = NX * amps[1], NY * amps[0]
    data = 34 * amps[1]
    return {"NAMPSYX": f"{amps[0]} {amps[1]}",
            "DATASEC": _sec(1, nx, 1, ny) if whole else _sec(1, data, 1, ny),
            "TRIMSEC": _sec(4, data - 3, 3, ny - 1),
            "BIASSEC": _sec(data + 3, nx - 1, 1, ny),
            "CCDSEC": _sec(1, nx, 1, ny) if whole else _sec(1, data, 1, ny)}


KINDS = {"q4h": ((2, 2), arcon, 2), "q2h": ((1, 2), arcon, 2), "p2h": ((2, 1), arcon, 2), "q4": ((2, 2), old, 0),
         "q2": ((1, 2), old, 0), "q1": ((1, 1), old, 0),
         "w2": ((1, 2), lambda a: old(a, True), 0)}


def write(folder):
    rng = np.random.default_rng(11)
    for kind, (amps, cards, pre) in KINDS.items():
        for name, what, level, exptime in (("z1", "zero", 0, 0.0), ("z2", "zero", 0, 0.0),
                                           ("z3", "zero", 0, 0.0), ("f1", "flat", 9000, 5.0),
                                           ("f2", "flat", 9300, 5.0), ("f3", "flat", 8800, 5.0),
                                           ("d1", "dark", 20, 60.0), ("d2", "dark", 21, 60.0),
                                           ("d3", "dark", 19, 60.0),
                                           ("o1", "object", 700, 30.0)):
            data = np.rint(pixels(amps, level, rng, pre)).astype(np.int16)
            hdu = fits.PrimaryHDU(data)
            hdu.header["OBJECT"] = f"{kind} {name}"
            hdu.header["IMAGETYP"] = what
            hdu.header["SUBSET"] = "V" if what in ("flat", "object") else ""
            hdu.header["EXPTIME"] = exptime
            hdu.header.update(cards(amps))
            hdu.writeto(folder / f"{kind}{name}.fits", overwrite=True)
            if name == "o1" and kind == "q4h":
                hdu.data = (data / 3.0).astype(np.float32)
                hdu.writeto(folder / "r4ho1.fits", overwrite=True)
    (folder / "bad.dat").write_text("# untrimmed single_readout\n10 10 5 40\n40 41 1 60\n"
                                    "20 30 12 12\n")
    (folder / "multi.dat").write_text("10 10 5 40\n")
