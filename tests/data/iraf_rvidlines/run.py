"""IRAF 2.18's rvidlines (noao.rv), for tests/test_rvidlines_iraf.py:

    python rvid_inputs.py <folder>                                     (harwood's venv)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> <results>        (PyRAF)
    python rvid_collect.py <results>                                   (harwood's venv)

Each run of a case in a process of its own (the task keeps its warning count in a
static), on a fresh copy of the folder, rvidlines and keywpars unlearned, the
observatory kpno (rv's parameter), the log to rvid.log and the database written
without asking unless the case says otherwise; the cursor from a file, the prompts
answered on the standard input, the graphs to metacode."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from rvid_cases import CASES


def one(case: str, index: int) -> None:
    from pyraf import iraf

    image, params, _cursor, _answers = CASES[case][index]
    iraf.noao(_doprint=0)
    iraf.rv(_doprint=0)
    iraf.unlearn("rvidlines")
    iraf.unlearn("keywpars")
    iraf.rv.observatory = "kpno"
    options = {"coordlist": "", "logfile": "rvid.log", "autowrite": "yes", **params}
    try:
        iraf.rvidlines(f"{image}.fits", cursor=f"cursor{index}", Stdout=f"out{index}.txt",
                       Stderr=f"err{index}.txt", StdoutG=f"g{index}.vdm", **options)
    except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
        with open(f"err{index}.txt", "a", encoding="utf-8") as fd:
            fd.write(f"ERROR: {error}\n")
    iraf.flpr()


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        one(sys.argv[2], int(sys.argv[3]))
        sys.exit()
    here = Path(__file__).resolve().parent
    fresh, results = (Path(a).resolve() for a in sys.argv[1:3])
    only = sys.argv[3:]
    for case, runs in CASES.items():
        if only and case not in only:
            continue
        work = results / case
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(fresh, work)
        for index, (_image, _params, cursor, answers) in enumerate(runs):
            (work / f"cursor{index}").write_text("\n".join(cursor) + "\n", encoding="utf-8")
            (work / f"answers{index}").write_text("".join(a + "\n" for a in answers),
                                                  encoding="utf-8")
            with open(work / f"answers{index}", encoding="utf-8") as stdin:
                done = subprocess.run([sys.executable, str(here / "run.py"), "--one", case,
                                       str(index)], cwd=work, stdin=stdin,
                                      capture_output=True, text=True, timeout=300,
                                      env={**os.environ, "PYTHONPATH": str(here)})
            if done.returncode:
                (work / f"err{index}.txt").write_text(done.stderr[-2000:], encoding="utf-8")
            print(case, index, done.returncode, flush=True)
