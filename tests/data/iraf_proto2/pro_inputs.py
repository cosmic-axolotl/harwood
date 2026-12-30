"""The files of tests/test_proto_iraf.py, written by harwood's Python and read by IRAF too."""

from pathlib import Path

import numpy as np
from astropy.io import fits

HEADS = {
    "h1": [("OBJECT", "M 92"), ("EXPTIME", 30.0), ("FILTER", "V"), ("OBSERVAT", "KPNO"),
           ("GAIN", 2.5), ("AIRMASS", 1.21), ("CCDSEC", "[1:12,1:9]"), ("NIGHT", 3)],
    "h2": [("OBJECT", "M 92"), ("EXPTIME", 60.0), ("FILTER", "V"), ("OBSERVAT", "KPNO"),
           ("GAIN", 2.5), ("AIRMASS", 1.28), ("CCDSEC", "[1:12,1:9]"), ("NIGHT", 3)],
    "h3": [("OBJECT", "M 13"), ("EXPTIME", 30.0), ("FILTER", "V"), ("OBSERVAT", "KPNO"),
           ("AIRMASS", 1.30), ("CCDSEC", "[1:12,1:9]"), ("NIGHT", 3), ("GAIN", 2.5)],
}

REGIONS = {
    "simple": ["circle 20 18 7.3", "box 40 5 55 12", "point 60 40", "ellipse 45 30 12 0.5 30"],
    "circles": ["circle 1 1 5", "circle 64 48 6.5", "circle 30.4 20.6 3.2", "circle 10 40 0.4",
                "circle -3 20 6", "circle 70 20 8", "circle 90 90 3", "circle 32 24 0"],
    "ellipses": ["ellipse 20 20 10 0.3 0", "ellipse 45 20 10 0.4 90",
                 "ellipse 20 38 9 0.6 135",
                 "ellipse 62 40 8 0.5 20", "ellipse 40 40 5 1 0", "ellipse 200 40 5 1 0"],
    "boxes": ["box 3.4 3.6 9.5 8.5", "box 20 20 10 10", "box 60 44 90 90", "box -5 30 4 34",
              "box 70 1 80 9", "rectangle 32 24 12 0.4 30", "rectangle 15 35 6 0.5 0",
              "rectangle 60 10 10 0.3 60"],
    "polygons": ["polygon 5 5 25 8 20 20 8 18", "polygon 30 10 50 10 50 30 30 30",
                 "polygon 10 30 20 45 5 45", "polygon 40 35 60 35 50 47 45 40 42 46",
                 "polygon 55.5 2.5 75 20 58 25"],
    "vectors": ["vector 5 5 30 20 2", "vector 40 5 40 30 1.5", "vector 10 40 60 40 1",
                "vector 5 5 5 5 2", "vector 60 45 45 20 0.5"],
    "ranges": ["columns 3-5,10", "lines 7,20-30x5", "columns 60-", "lines 99",
               "point 1 1"],
    "step": ["columns 5x20"], "steps": ["lines 5x20", "columns 2-50x7"],
    "nine": ["columns 9a"],
    "pies": ["pie 32 24 10 60", "pie 10 10 350 20", "pie 50 40 90 300", "pie 32 24 40 40",
             "pie 32 24 0 90"],
    "annuli": ["cannulus 20 24 5 10", "cannulus 45 24 0.3 6", "cannulus 60 5 4 9",
               "cannulus 10 40 5 3"],
    "eannuli": ["eannulus 20 24 5 12 0.5 30", "eannulus 50 24 3 10 0.7 0",
                "eannulus 60 44 4 9 0.6 90"],
    "rannuli": ["rannulus 20 24 5 12 0.5 30", "rannulus 48 24 4 9 0.7 0",
                "rannulus 60 44 4 9 0.6 80"],
    "pannuli": ["pannulus 3 10 10 25 12 22 25 9 22", "pannulus 2 40 20 55 20 55 35 40 35"],
    "wrong": ["circle 10 10", "blob 1 2 3", "", "box 1 2 3", "polygon 1 1 2 2", "cir 40 20 5",
              "point 5", "Circle 20 20 4", "# circle 5 5 2", "ellipse 10 10 4 0.5",
              "circle 30,30,5", "points 3 3", "columns", "pie 10 10 20", "rect 50 40 4 0.5 0"],
    "exprs": ["circle (20, 20, 8) && circle (26, 20, 8)",
              "circle (45, 30, 6) || box (40,2,50,6)",
              "(p == 0) && lines (\"44-46\")", "!circle (32, 24, 40)"],
    "blob": ["circle 20 20 5", "blob (3) > 2", "point 40 40"],
    "mixed": ["circle 20 20 8", "(p == 0) && box (15, 15, 40, 25)", "point 1 1",
              "J > 40 && (I > 50)"],
}


def write(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261230)
    y, x = np.mgrid[1:49, 1:65]
    r = 100 + 0.3 * x + rng.normal(0, 3, x.shape)
    for xc, yc, peak in ((20.3, 18.6, 900), (45, 30, 400), (62.4, 5.2, 700), (3, 44, 500)):
        r = r + peak * np.exp(-((x - xc) ** 2 + (y - yc) ** 2) / 4.5)
    images = {"r": r.astype("f4"), "s": np.round(r).astype("i2"),
              "i": np.round(r * 300).astype("i4"), "d": r.astype("f8"),
              "u": np.round(r * 40).astype("u2"), "c": np.full((9, 12), 7.0, "f4"),
              "n": (r - 150).astype("f4"), "l": r[10].astype("f4")}
    for name, data in images.items():
        hdu = fits.PrimaryHDU(data)
        hdu.header["OBJECT"] = f"image {name}"
        hdu.writeto(folder / f"{name}.fits", overwrite=True)
    for name, cards in HEADS.items():
        hdu = fits.PrimaryHDU(np.full((9, 12), 5, "i2"))
        for key, value in cards:
            hdu.header[key] = value
        hdu.header.insert("FILTER", ("", ""))
        hdu.header.insert("GAIN", ("", ""))
        hdu.header.insert("GAIN", ("", ""))
        hdu.header["COMMENT"] = "the same in all"
        hdu.header["COMMENT"] = f"only in {name}"
        hdu.writeto(folder / f"{name}.fits", overwrite=True)
    for name, lines in REGIONS.items():
        (folder / f"{name}.reg").write_text("\n".join(lines) + "\n")
    (folder / "macros.db").write_text("two(a,b)\tcircle (a, b, 5) || circle (b, a, 5)\n")
    (folder / "macro.reg").write_text("two(20,30)\ncircle (50, 10, 4)\n")
    (folder / "t1.txt").write_text(
        "a1 b1 c1 d1\n# a comment line\n\n  a2\tb2  'c 2' d2\na3 b3\n"
        "a4,b4 c4 d4 \"e \\\" 4\"\n"
        "   \na5 b5 c5 d5 e5 f5\n")
    (folder / "t2.txt").write_text("\n".join(f"{k} {k}0" for k in range(1, 11)))
    (folder / "t3.txt").write_text("x\ny\nz\n")
    (folder / "long.txt").write_text("w" * 100 + "\n" + "v" * 170 + "\nshort\n")
    (folder / "tab.txt").write_text("1 1\n2 4\n3 9.5\n4 15\n6 37\n9 80\n10.5 60\n")
    (folder / "down.txt").write_text("10 1\n8 5\n5 7\n2 3\n1 0\n")
    (folder / "two.txt").write_text("1 1\n3 5\n")
    (folder / "one.txt").write_text("4 9\n")
    (folder / "bad.txt").write_text("1 1\nx y\n2 3 # c\n\n4 5\n6\n7 2\n")
    (folder / "none.txt").write_text("")
    (folder / "xs.txt").write_text("1\n0.5\n2.5\n3\n5.25\n8\n10.5\n12\n2.2\n-3\n1e1\n")
    (folder / "xs2.txt").write_text("4 7\n\nq\n6.5\n")


if __name__ == "__main__":
    import sys

    write(Path(sys.argv[1]))
