"""IRAF 2.18's apfile, for tests/test_apfile_iraf.py:

    python af_inputs.py <folder>/fresh                                  (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder>             (PyRAF)

A process for each case -- the fit keeps a static variable from one run to the next --
four at a time; writes apfile.json beside this file's cases into <folder>."""

import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from af_cases import CASES  # noqa: E402

FILES = ("out.txt", "err.txt", "o.apercors", "o.mags", "o.log")


def one(case: str) -> None:
    from pyraf import iraf

    files, columns, params = CASES[case]
    iraf.noao(_doprint=0)
    iraf.digiphot(_doprint=0)
    iraf.photcal(_doprint=0)
    iraf.unlearn("apfile")
    try:
        iraf.apfile(files, columns, 20, "o.apercors", magfile="o.mags", logfile="o.log",
                    interactive=False, Stdout="out.txt", Stderr="err.txt", **params)
    except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
        with open("err.txt", "a", encoding="utf-8") as fd:
            fd.write(f"ERROR: {error}\n")


def run(folder: Path, case: str) -> dict:
    work = folder / "results" / case
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(folder / "fresh", work)
    subprocess.run([sys.executable, str(HERE / "run.py"), "--one", case], cwd=work,
                   stdin=subprocess.DEVNULL, capture_output=True, timeout=100, check=False)
    return {name: (work / name).read_text(encoding="utf-8").splitlines()
            if (work / name).exists() else None for name in FILES}


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        one(sys.argv[2])
    else:
        where = Path(sys.argv[1]).resolve()
        with ThreadPoolExecutor(4) as pool:
            found = dict(zip(CASES, pool.map(lambda c: run(where, c), CASES), strict=True))
        (where / "apfile.json").write_text(json.dumps(found, indent=0), encoding="utf-8")
