"""IRAF 2.18's iids, for tests/test_iids_iraf.py, in IRAF's own cl:

    HOME=<scratch with .iraf> python3 run.py <folder>

writes iids.json (what each case printed, its log and the headers) and iids.npz (the
pixels of the images it made or changed). Any python with astropy."""

import json
import os
import re
import resource
import subprocess
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from iids_cases import CASES
from iids_inputs import write

SKIP = ("SIMPLE", "BITPIX", "EXTEND", "ORIGIN", "DATE", "IRAF-TLM", "COMMENT", "")


def limit() -> None:
    resource.setrlimit(resource.RLIMIT_FSIZE, (5_000_000, 5_000_000))


def session(folder: Path, name: str) -> str:
    said = ["reset stdgraph = \"xterm\"", "noao", "imred", "iids"]
    for line in CASES[name]:
        plot = " >G mc" if "cursor=" in line else ""
        said += [f"{line} >>& {name}.out{plot}", "sleep 1"]
    try:
        done = subprocess.run(["irafcl"], cwd=folder, input="\n".join([*said, "logout", ""]),
                              capture_output=True, text=True, errors="replace", timeout=60,
                              preexec_fn=limit)
        return done.stdout[-400:]
    except subprocess.TimeoutExpired:
        return "no end"


def main(top: Path, only) -> None:
    top.mkdir(parents=True, exist_ok=True)
    out, pixels = {}, {}
    for name in CASES:
        if only and name not in only:
            continue
        folder = top / name
        folder.mkdir()
        write(folder)
        for f in folder.iterdir():      # IRAF's header cache goes by the second
            os.utime(f, (1.7e9, 1.7e9))
        before = {f.name: f.read_bytes() for f in folder.iterdir()}
        tail = session(folder, name)
        file = folder / f"{name}.out"
        case = out[name] = {"out": file.read_text(errors="replace") if file.exists() else tail,
                            "end": tail[-160:],
                            "images": {}}
        for text in ("st", "stats", "database/idw.0001", "database/idw.0002"):
            if (folder / text).exists():
                case.setdefault("files", {})[text] = re.sub(
                    r"(IRAF V\S+) \S+@\S+", r"\1 user@host", (folder / text).read_text())
        for f in sorted(folder.glob("*.fits")):
            if before.get(f.name) == f.read_bytes():
                continue
            if f.read_bytes()[:6] != b"SIMPLE":
                case["images"][f.name] = "no header: IRAF died writing it"
                continue
            with fits.open(f, memmap=False) as hdus:
                header = hdus[0].header
                case["images"][f.name] = {"bitpix": header["BITPIX"], "cards": {
                    k: header[k] for k in header if k not in SKIP}}
                pixels[f"{name}/{f.name}"] = hdus[0].data
        gone = sorted(n for n in before if not (folder / n).exists())
        if gone:
            case["gone"] = gone
        print(name, len(case["images"]), case["out"][-100:].replace("\n", "|"), flush=True)
    here = top if only else Path(__file__).resolve().parent
    (here / "iids.json").write_text(json.dumps(out, indent=0) + "\n")
    np.savez_compressed(here / "iids.npz", **pixels)


main(Path(sys.argv[1]).resolve(), sys.argv[2:])
