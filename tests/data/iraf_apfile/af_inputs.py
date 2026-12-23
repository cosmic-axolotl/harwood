"""apfile's inputs: the Skinakas photometry of ../iraf_photcal/apfile as a program of
one's own would write it, a line a star (python af_inputs.py <folder>, harwood's venv).

plain   the columns in mkapfile's order;
other   another order, a star's name first, comments and blank lines, and the images' stars
        not together;
one, two  the same images in two files;
bad     lines cut short and words where numbers go;
radii   one image measured in apertures half as large again."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "iraf_photcal" / "apfile"
N = 20


def rows():
    from harwood.core.photcal.photfiles import read

    out = []
    for name in (SOURCE / "all.lis").read_text(encoding="utf-8").split()[:6]:
        table = read(SOURCE / name)
        for k, row in enumerate(table, 1):
            def get(key, row=row):
                text = str(row[key])
                return "INDEF" if text in ("--", "nan", "") else text
            out.append({"id": f"st{k}", "image": get("IMAGE"), "x": get("XCENTER"),
                        "y": get("YCENTER"), "f": get("IFILTER"), "t": get("ITIME"),
                        "a": get("XAIRMASS"), "o": get("OTIME"),
                        "rap": [get(f"RAPERT{i}") for i in range(1, N + 1)],
                        "mag": [get(f"MAG{i}") for i in range(1, N + 1)],
                        "merr": [get(f"MERR{i}") for i in range(1, N + 1)]})
    return out


def write(where: Path) -> None:
    where.mkdir(parents=True, exist_ok=True)
    stars = rows()

    def plain(s):
        return " ".join([s["image"], s["x"], s["y"], s["f"], s["t"], s["a"], s["o"],
                         *s["rap"], *s["mag"], *s["merr"]])

    def other(s):
        return " ".join([s["id"], s["f"], *s["mag"], *s["merr"], s["y"], s["x"], *s["rap"],
                         s["image"], s["a"], s["t"], s["o"], "end"])

    def put(name, lines):
        (where / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    put("plain.txt", [plain(s) for s in stars])
    turned = stars[::3] + stars[1::3] + stars[2::3]
    put("other.txt", ["# my own photometry", ""] + [other(s) for s in turned[:5]] + [""]
        + [other(s) for s in turned[5:]])
    put("one.txt", [plain(s) for s in stars[::2]])
    put("two.txt", [plain(s) for s in stars[1::2]])
    broken = [plain(s) for s in stars]
    broken[1] = " ".join(broken[1].split()[:40])
    broken[4] = broken[4].replace(stars[4]["x"], "here", 1)
    put("bad.txt", broken)
    wide = []
    for s in stars:
        if s["image"] == stars[-1]["image"]:
            s = {**s, "rap": [f"{1.5 * float(r):.3f}" for r in s["rap"]]}
        wide.append(plain(s))
    put("radii.txt", wide)
    put("obs.dat", [f"{name} V 30.0 1.{k}5 0{k}:10:00" for k, name in
                    enumerate(dict.fromkeys(s["image"] for s in stars))])


if __name__ == "__main__":
    write(Path(sys.argv[1]))
