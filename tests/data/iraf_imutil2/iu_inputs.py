"""The images of the gabarito of images.imutil's last seven tasks: python iu_inputs.py
<folder> (harwood's venv). They add to ../iraf_imjoin's."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent

COMFILE = """# the commands of a night
default_pars update=yes verify=no show=yes

  add_blank "   INSTRUMENT   " add+ after=OBSERVER
FILTER "R" "the filter of the night"
GAIN 2.5 "e-/ADU" add+
newint 7 "an integer" addonly=yes
gain 9 "again" addonly+
OBSERVER . .
airmass delete+
RDNOISE READOUT rename+
history "done by the command file" add+
EXPTIME "(exptime * 2)" "doubled"
NOTTHERE 5 "none"
quiet 1 "said nothing" add+ show-
kept 1 "not written" add+ update=no
"""

TEXT = """This is a text file whose first line is much longer than the \
seventy-one columns that a card has.
short line
\ttabbed line
"""


def write(where: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "imjoin_inputs", HERE.parent / "iraf_imjoin" / "ij_inputs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.write(where)
    rng = np.random.default_rng(29)

    def put(name, data, **cards):
        hdu = fits.PrimaryHDU(data)
        hdu.header["OBJECT"] = f"image {name}"
        for key, value in cards.items():
            hdu.header[key.replace("_", "-")] = value
        hdu.writeto(where / f"{name}.fits", overwrite=True)

    x = np.concatenate([[0, 1, -1, 0.5, -0.5, 2, -2, 10, -10, 40, -40, 88, -88, 1e-6, 1000,
                         -1000, 3e4, 0.999, 1.001, 37, 38.5, -37, -37.5, 5e8],
                        rng.normal(0, 3, 24)])
    put("fr", x.reshape(6, 8).astype(np.float32))
    put("fd", x.reshape(6, 8))
    whole = np.concatenate([[0, 1, -1, 2, -2, 38, -38, 1000, -1000, 32767, -32768, 100],
                            rng.integers(-50, 50, 12)]).reshape(4, 6)
    put("fs", whole.astype(np.int16))
    put("fi", (whole * 1000).astype(np.int32))
    put("fu", (np.abs(whole) * 2 % 65536).astype(np.uint16))
    ratio = rng.normal(500, 60, (5, 7)).astype(np.float32)
    ratio[2, 3] = ratio[0, 0] = 0
    put("dr", ratio)
    put("dd", rng.normal(1.0, 0.2, (5, 7)))
    put("ds", rng.integers(-5, 900, (5, 7)).astype(np.int16))
    put("d3", rng.normal(10, 1, (3, 5, 7)).astype(np.float32))
    put("four", rng.integers(0, 999, (2, 3, 4, 5)).astype(np.int16))
    for n in range(1, 7):
        put(f"t{n}", (rng.normal(100 * n, 9, (4, 5))).astype(np.float32), TILE=n)
        put(f"n{n}", rng.integers(0, 100 * n, (4, 5)).astype(np.int16))
    for name in ("h1", "h2"):
        header = fits.Header()
        header["OBJECT"] = ("sky flat", "what it is")
        header["OBSERVER"] = ("A. Person", "who")
        header["EXPTIME"] = (20, "seconds")
        header["AIRMASS"] = (1.25, "at the start")
        header["FILTER"] = "V"
        header["RDNOISE"] = 4.5
        header["SHUTTER"] = (True, "open")
        header["S-FLAG"] = 1 if name == "h1" else 0
        header["DATE-OBS"] = "2026-12-30"
        header["HISTORY"] = "first history"
        header["LASTKEY"] = (3, "the last one")
        fits.PrimaryHDU(np.zeros((3, 4), np.int16), header).writeto(where / f"{name}.fits",
                                                                  overwrite=True)
    (where / "commands").write_text(COMFILE, encoding="utf-8")
    (where / "text").write_text(TEXT, encoding="utf-8")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
