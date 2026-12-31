"""IRAF 2.18's pcol, pcols, prow, prows, pvector, phistogram, pradprof and velvect, for
tests/test_plotvector_iraf.py:

    python pv_inputs.py <folder>                                        (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> <results>    (PyRAF)
    python pv_collect.py <results>                                     (harwood's)

Each case in a process of its own, on a fresh copy of the inputs, the task unlearned, its
plot to stdvdm (kept as vdm), both streams kept."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from pv_cases import CASES


def one(case: str) -> None:
    from pyraf import iraf

    task, operands, params = CASES[case]
    iraf.plot(_doprint=0)
    iraf.unlearn(task)
    vdm = Path(iraf.osfn("uparm$")) / "vdm"
    vdm.unlink(missing_ok=True)
    params = {k: iraf.INDEF if v == "INDEF" else v for k, v in params.items()}
    params["graphics" if task == "pradprof" else "device"] = "stdvdm"
    try:
        getattr(iraf, task)(*operands, Stdout="out.txt", Stderr="err.txt", **params)
    except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
        with open("err.txt", "a", encoding="utf-8") as fd:
            fd.write(f"ERROR: {error}\n")
    if vdm.exists():
        shutil.copy(vdm, "vdm")
    iraf.flpr()


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        one(sys.argv[2])
        sys.exit()
    here = Path(__file__).resolve().parent
    fresh, results = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    only = sys.argv[3:]
    for case in CASES:
        if only and case not in only:
            continue
        work = results / case
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(fresh, work)
        done = subprocess.run([sys.executable, str(here / "run.py"), "--one", case],
                              cwd=work, stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=120,
                              env={**os.environ, "PYTHONPATH": str(here)})
        if done.returncode:
            (work / "err.txt").write_text(done.stderr[-2000:], encoding="utf-8")
        shutil.rmtree(work / "pyraf", ignore_errors=True)
        print(case, done.returncode, flush=True)
