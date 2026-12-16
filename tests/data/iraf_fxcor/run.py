"""IRAF 2.18's fxcor (noao.rv), for tests/test_fxcor_iraf.py:

    python inputs.py <folder>                                    (harwood's venv)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder>      (PyRAF)

Each case in a process of its own, on a fresh copy of the folder, fxcor and its
psets unlearned, the observatory kpno, in batch, the output to fx unless the case
says; pset.name goes to that pset. What it printed and
warned of, fx.txt and fx.log, and the headers fxcor may have updated, to
fxcor.json."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from cases import CASES

UPDATED = ("HJD", "MJD-OBS", "VOBS", "VHELIO")


def one(case: str) -> None:
    from pyraf import iraf

    objects, templates, params = CASES[case]
    iraf.noao(_doprint=0)
    iraf.rv(_doprint=0)
    for t in ("fxcor", "continpars", "filtpars", "keywpars"):
        iraf.unlearn(t)
    iraf.rv.observatory = "kpno"
    p = dict(params)
    for k in list(p):
        if "." in k:
            pset, name = k.split(".")
            setattr(getattr(iraf, pset), name, p.pop(k))
    options = {"output": "fx", "interactive": "no", "ccftype": "text", **p}
    try:
        iraf.fxcor(objects, templates, Stdout="out.txt", Stderr="err.txt", **options)
    except Exception as error:  # noqa: BLE001
        with open("err.txt", "a", encoding="utf-8") as fd:
            fd.write(f"ERROR: {error}\n")
    iraf.flpr()


def cards(path: Path) -> dict:
    """The primary header's UPDATED cards, as their text (no astropy in PyRAF's
    python)."""
    raw = path.read_bytes()
    out = {}
    for i in range(0, len(raw), 80):
        card = raw[i:i + 80].decode("ascii", "replace")
        key = card[:8].strip()
        if key == "END":
            break
        if key in UPDATED and card[8:10] == "= ":
            out[key] = card[10:].split("/")[0].strip()
    return out


def main(folder: str) -> None:
    base = Path(folder).resolve()
    gold = {}
    for case in CASES:
        work = base.parent / f"run_{case}"
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(base, work)
        subprocess.run([sys.executable, __file__, "--one", case], cwd=work, check=False,
                       stdin=subprocess.DEVNULL, timeout=300)
        got = {}
        for name in ("out.txt", "err.txt", "fx.txt", "fx.log"):
            f = work / name
            got[name] = f.read_text(encoding="utf-8", errors="replace") if f.exists() else None
        got["headers"] = {}
        for f in sorted(work.glob("*.fits")):
            found = cards(f)
            if found:
                got["headers"][f.stem] = found
        gold[case] = got
        shutil.rmtree(work, ignore_errors=True)
    Path(__file__).with_name("fxcor.json").write_text(
        json.dumps(gold, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        one(sys.argv[2])
    else:
        main(sys.argv[1])
