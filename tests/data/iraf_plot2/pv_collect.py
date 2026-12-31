"""What IRAF did in each case, as plot2.json: both streams, what pvector wrote, and from the
metacode the frame's window, viewport and transforms, its texts and where they are, and every
polyline and polymarker (as iraf_graph's gr_collect.py has them)."""

import json
import re
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from pv_cases import CASES

LINE, MARKER, TEXT, PLSET, WCS = 9, 10, 11, 15, 26


def instructions(path):
    words = np.fromfile(path, dtype="<i2")
    i = 0
    while i < len(words):
        opcode, length = int(words[i + 1]), int(words[i + 2])
        yield opcode, words[i + 3:i + length]
        i += length


def frame(path):
    out = {"window": None, "transforms": None, "text": [], "at": [], "drawn": []}
    style = [1, 1, 100]
    for opcode, data in instructions(path):
        if opcode == WCS:
            values = np.frombuffer(data[1:].tobytes(), dtype="<f4")[::2]
            ints = np.frombuffer(data[1:].tobytes(), dtype="<i4")[::2]
            out["window"] = [float(v) for v in values[:8]]
            out["transforms"] = [int(t) for t in ints[8:10]]
        elif opcode == PLSET:
            style = [int(data[0]), int(data[2]), int(data[1])]
        elif opcode == TEXT:
            text = "".join(chr(c) for c in data[3:3 + int(data[2])])
            if not re.match(r"\S+@\S+|NOAO/IRAF|Community", text):    # sysid's banner
                out["text"].append(text)
                out["at"].append([int(data[0]) & 0xffff, int(data[1]) & 0xffff])
        elif opcode in (LINE, MARKER):
            points = data[1:1 + 2 * int(data[0])].astype(int).reshape(-1, 2) & 0xffff
            out["drawn"].append(["line" if opcode == LINE else "marker", *style[:2],
                                 points.tolist(), len(out["text"]), style[2]])
    return out


results = Path(sys.argv[1])
gold = {}
for case in CASES:
    work = results / case
    entry = {name: (work / f"{name}.txt").read_text(encoding="utf-8", errors="replace")
             if (work / f"{name}.txt").exists() else "" for name in ("out", "err")}
    if (work / "vdm").exists():
        entry["frame"] = frame(work / "vdm")
    if (work / "vec.txt").exists():
        entry["vector"] = (work / "vec.txt").read_text(encoding="utf-8")
    if (work / "vec.fits").exists():
        data, header = fits.getdata(work / "vec.fits", header=True)
        entry["image"] = {"data": [float(v) for v in data], "VSLICE": header["VSLICE"]}
    gold[case] = entry
Path(__file__).with_name("plot2.json").write_text(json.dumps(gold, separators=(",", ":")),
                                                   encoding="utf-8")
