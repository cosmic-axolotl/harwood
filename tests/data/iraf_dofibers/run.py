"""IRAF 2.18's dofibers, for tests/test_dofibers_iraf.py:

    python df_inputs.py <folder>/fresh                                  (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> [K N]       (PyRAF)
    HOME=<the same> python3 run.py --cl <folder> CASE                   (after those)
    python run.py --collect <folder>                                    (harwood's)

Each case in a folder of its own (K N: the K-th of every N cases). The reference apertures,
which dofibers only makes by hand, are made first with its own apscript and every answer
YES; identify's keys come from a file. The cases of BY_CL go through irafcl instead."""

import base64
import importlib.util
import json
import os
import re
import shutil
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dofibers_cases", HERE / "df_cases.py")
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)


def said(value):
    return ("yes" if value else "no") if isinstance(value, bool) else value


def run(folder: Path, first: int, every: int) -> None:
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.imred(_doprint=0)
    iraf.specred(_doprint=0)
    package = iraf.specred
    # PyRAF refuses doarcs's `interactive=!batch`, a boolean where reidentify has words.
    script = Path(iraf.osfn("noao$imred/src/fibers/doarcs.cl"))
    patched = folder / f"doarcs{first}.cl"
    patched.write_text(script.read_text(encoding="utf-8").replace(
        "interactive=!batch", 'interactive="yes"'), encoding="utf-8")
    shutil.copy(script.with_suffix(".par"), patched.with_suffix(".par"))
    iraf.task(doarcs=str(patched), PkgName="specred", PkgBinary="", Redefine=1)
    for name, case in list(cases.CASES.items())[first::every]:
        if name in cases.BY_CL:
            continue
        work = folder / "results" / name
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(folder / "fresh", work)
        iraf.chdir(str(work))
        (work / "table").write_text(cases.TABLE, encoding="utf-8")
        (work / "q").write_text("0 0 1 y\n0 0 1 q\n", encoding="utf-8")
        (work / "auto").write_text("0 0 1 q\n", encoding="utf-8")
        (work / "a").write_text("yes\n" * 30, encoding="utf-8")
        package.dispaxis, package.logfile, package.verbose = 2, "log.txt", "yes"
        package.database, package.observatory, package.plotfile = "database", "kpno", ""
        iraf.identify.cursor, iraf.autoidentify.cursor = "q", "auto"
        iraf.dispcor1.change = "no"
        iraf.dispcor1.setParam("change.p_mode", "h")
        iraf.reidentify.answer = "NO"
        iraf.reidentify.setParam("answer.p_mode", "h")
        for task in (package.params, iraf.dofibers, package.apscript):
            task.unlearn()
        package.params.f_interactive = "no"
        given = {}
        for key, value in case.items():
            if key == "observatory":
                continue
            if key in cases.OWN:
                given[key] = str(value) if key in ("crval", "cdelt") else said(value)
            else:
                package.params.setParam(key, said(value))
        try:
            (work / "database").mkdir()
            script = package.apscript
            script.nfind, script.width, script.t_width = 12, 5.0, 5.0
            script.minsep, script.maxsep, script.radius = 6.0, 13.0, 6.0
            script("flat", references="", apidtable=case["apidtable"], ansfind="YES",
                   ansrecenter="NO", ansresize="YES", ansedit="NO", anstrace="YES",
                   ansfittrace="NO", ansextract="NO", mode="h", Stdout="ap.txt",
                   Stderr="aperr.txt")
            shutil.copy(work / "database" / "apflat",
                        work / "database" / f"apflat{case['apidtable']}.ms")
            iraf.dofibers(redo="no", update="no", skyedit="no", mode="h", Stdin="a",
                          Stdout="out.txt", Stderr="err.txt", **given)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            with open("err.txt", "a", encoding="utf-8") as fd:
                fd.write(f"ERROR: {error}\n")
        print(name, flush=True)


SCRIPT = """set imtype="fits"
reset stdgraph = "xterm"
stty xterm nlines=24
noao
imred
specred
specred.dispaxis=2
specred.logfile="log.txt"
specred.verbose=yes
specred.database="database"
specred.observatory="kpno"
specred.plotfile=""
identify.cursor="q"
autoidentify.cursor="auto"
dispcor1.change.p_mode="h"
dispcor1.change=no
reidentify.answer="NO"
reidentify.answer.p_mode="h"
params.f_interactive=no
dofibers.redo=no
dofibers.update=no
dofibers.skyedit=no
"""


def by_cl(folder: Path, name: str) -> None:
    """One case in IRAF's own CL, with the apertures of the case `plain`."""
    import subprocess

    work, plain = folder / "results" / name, folder / "results" / "plain"
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(folder / "fresh", work)
    (work / "database").mkdir()
    for made in ("apflat", "apflatfibres.dat.ms"):
        shutil.copy(plain / "database" / made, work / "database" / made)
    (work / "q").write_text("0 0 1 y\n0 0 1 q\n", encoding="utf-8")
    (work / "auto").write_text("0 0 1 q\n", encoding="utf-8")
    params, own = "", []
    for key, value in cases.CASES[name].items():
        if key == "observatory":
            continue
        text = f'"{value}"' if isinstance(value, str) or key in ("crval", "cdelt") \
            else str(said(value))
        if key in cases.OWN:
            own.append(f"{key}={text}")
        else:
            params += f"params.{key}={text}\n"
    (work / "run.cl").write_text(
        SCRIPT + params + f"dofibers ({', '.join(own)}, mode=\"h\")\nlogout\n",
        encoding="utf-8")
    with open(work / "run.cl", encoding="utf-8") as script, \
            open(work / "screen", "wb") as screen:
        subprocess.run(["irafcl"], cwd=work, stdin=script, stdout=screen,
                       stderr=subprocess.STDOUT, timeout=90, check=False,
                       env=os.environ | {"TERM": "xterm"})
    text = (work / "screen").read_bytes().decode("ascii", "ignore")
    (work / "out.txt").write_text(re.sub(r"[^\n -~]", "", text), encoding="utf-8")
    print(name, flush=True)


def collect(folder: Path) -> None:
    import numpy as np
    from astropy.io import fits

    out = {}
    for name in cases.CASES:
        work = folder / "results" / name
        case = out[name] = {"images": {}}
        for kind in ("out", "err"):
            path = work / f"{kind}.txt"
            if path.exists() and path.stat().st_size:
                case[kind] = [line for line in path.read_text(encoding="utf-8").splitlines()
                              if re.search(r"refspec|w1 =| - Ap|shift =|ERROR", line)
                              and "/home/" not in line]
        for path in sorted(work.glob("*.fits")):
            if (folder / "fresh" / path.name).exists():
                continue
            with fits.open(path) as hdul:
                raw, head = np.asarray(hdul[0].data, np.float32), hdul[0].header
            wat = "".join(str(head[k]).ljust(68) for k in sorted(head)
                          if k.startswith("WAT2_"))
            case["images"][path.name] = {
                "shape": list(raw.shape), "crval": head.get("CRVAL1"), "cd": head.get("CD1_1"),
                "aps": [head[f"APNUM{i}"].split() for i in range(1, 99)
                        if f"APNUM{i}" in head],
                "ids": [str(head.get(f"APID{i}", "")) for i in range(1, raw.shape[0] + 1)]
                if raw.ndim == 2 else [],
                "specs": [m.split() for m in re.findall(r'spec\d+ = "([^"]*)"', wat)],
                "data": base64.b64encode(zlib.compress(raw.tobytes(), 9)).decode()}
    (HERE / "dofibers.json").write_text(json.dumps(out, indent=0), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    elif sys.argv[1] == "--cl":
        by_cl(Path(sys.argv[2]).resolve(), sys.argv[3])
    else:
        K, N = map(int, sys.argv[2:4]) if len(sys.argv) > 2 else (0, 1)
        run(Path(sys.argv[1]).resolve(), K, N)
