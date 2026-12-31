"""IRAF 2.18's quadred, for tests/test_quadred_iraf.py, in IRAF's own cl:

    HOME=<scratch with .iraf> python3 run.py <folder>

writes quadred.json (what each case printed, its log and the headers) and quadred.npz (the
pixels of the images it made or changed). Any python with astropy."""

import json
import os
import resource
import subprocess
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from quad_cases import CASES
from quad_inputs import write

SKIP = ("SIMPLE", "BITPIX", "EXTEND", "ORIGIN", "DATE", "IRAF-TLM", "COMMENT", "", "CCDMEANT")


def limit() -> None:
    resource.setrlimit(resource.RLIMIT_FSIZE, (5_000_000, 5_000_000))


def session(folder: Path, name: str) -> str:
    said = ["noao", "imred", "quadred", "unlearn quadproc qccdproc", "logfile=\"log\"",
            "instrument=\"\"", "backup=\"\"", "pixeltype=\"real real\"", "verbose-"]
    for line in CASES[name]:
        if "=" in line.split()[0] or line == "verbose+":
            said.append(line)
        else:
            said += [f"{line} >>& {name}.out", "sleep 1"]
    try:
        done = subprocess.run(["irafcl"], cwd=folder, input="\n".join([*said, "logout", ""]),
                              capture_output=True, text=True, errors="replace", timeout=40,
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
        if (folder / "log").exists():
            case["log"] = (folder / "log").read_text()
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
    here = Path(__file__).resolve().parent if not only else top
    (here / "quadred.json").write_text(json.dumps(out, indent=0) + "\n")
    np.savez_compressed(here / "quadred.npz", **pixels)


main(Path(sys.argv[1]).resolve(), sys.argv[2:])
