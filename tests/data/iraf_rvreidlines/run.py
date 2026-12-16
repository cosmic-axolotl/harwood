"""IRAF 2.18's rvreidlines (noao.rv), for tests/test_rvreidlines_iraf.py:

    python inputs.py <folder>                                    (harwood's venv)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder>      (PyRAF)

Each case in a process of its own, on a fresh copy of the folder, rvreidlines,
rvidlines and keywpars unlearned, the observatory kpno, the log to rvreid.log
unless the case says; what it printed, warned of and logged, and the database
afterwards, to rvreidlines.json."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from cases import CASES


def one(case: str) -> None:
    from pyraf import iraf

    ref, imgs, params = CASES[case]
    iraf.noao(_doprint=0)
    iraf.rv(_doprint=0)
    for t in ("rvreidlines", "rvidlines", "keywpars"):
        iraf.unlearn(t)
    iraf.rv.observatory = "kpno"
    p = dict(params)
    for k in ("ftype", "fwidth", "zwidth"):
        if k in p:
            setattr(iraf.rvidlines, k, p.pop(k))
    options = {"logfiles": "rvreid.log", "interactive": "no", **p}
    try:
        iraf.rvreidlines(ref, imgs, Stdout="out.txt", Stderr="err.txt", **options)
    except Exception as error:  # noqa: BLE001
        with open("err.txt", "a", encoding="utf-8") as fd:
            fd.write(f"ERROR: {error}\n")
    iraf.flpr()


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
        for name in ("out.txt", "err.txt", "rvreid.log", "second.log"):
            f = work / name
            got[name] = f.read_text(encoding="utf-8", errors="replace") if f.exists() else None
        got["database"] = {f.name: f.read_text(encoding="utf-8")
                           for f in sorted((work / "database").glob("id*"))}
        gold[case] = got
        shutil.rmtree(work, ignore_errors=True)
    Path(__file__).with_name("rvreidlines.json").write_text(
        json.dumps(gold, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        one(sys.argv[2])
    else:
        main(sys.argv[1])
