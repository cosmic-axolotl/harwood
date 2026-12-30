"""IRAF 2.18's dohydra, doargus and do3fiber, for tests/test_dohydra_iraf.py:

    python hy_inputs.py <folder>/fresh                                  (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> [K N]       (PyRAF)
    python run.py --collect <folder>                                    (harwood's)

As tests/data/iraf_dofibers/run.py, which see."""

import base64
import importlib.util
import json
import re
import shutil
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dohydra_cases", HERE / "hy_cases.py")
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)


def said(value):
    return ("yes" if value else "no") if isinstance(value, bool) else value


def run(folder: Path, first: int, every: int) -> None:
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.imred(_doprint=0)
    # PyRAF refuses kpnocoude's identify.par, where match is "0.2.".
    coude = folder / f"kpnocoude{first}"
    shutil.rmtree(coude, ignore_errors=True)
    shutil.copytree(iraf.osfn("noao$imred/kpnocoude/"), coude)
    par = coude / "identify.par"
    par.write_text(par.read_text(encoding="utf-8").replace("0.2.", "0.2"), encoding="utf-8")
    iraf.set(kpnocoude=f"{coude}/")
    script = Path(iraf.osfn("noao$imred/src/fibers/doarcs.cl"))
    # PyRAF refuses doarcs's `interactive=!batch`, a boolean where reidentify has words.
    patched = folder / f"doarcs{first}.cl"
    patched.write_text(script.read_text(encoding="utf-8").replace(
        "interactive=!batch", 'interactive="yes"'), encoding="utf-8")
    shutil.copy(script.with_suffix(".par"), patched.with_suffix(".par"))
    packages = {"dohydra": "hydra", "doargus": "argus", "do3fiber": "kpnocoude"}
    for name, (task, case) in list(cases.CASES.items())[first::every]:
        where = packages[task]
        getattr(iraf, where)(_doprint=0)
        package = getattr(iraf, where)
        iraf.task(doarcs=str(patched), PkgName=where, PkgBinary="", Redefine=1)
        main = getattr(package, task)
        work = folder / "results" / name
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(folder / "fresh" / task, work)
        iraf.chdir(str(work))
        for table, text in cases.REPLACE.items():
            (work / table).write_text(text, encoding="utf-8")
        (work / "q").write_text("0 0 1 y\n0 0 1 q\n", encoding="utf-8")
        (work / "auto").write_text("0 0 1 q\n", encoding="utf-8")
        (work / "a").write_text("yes\n" * 30, encoding="utf-8")
        package.dispaxis, package.logfile, package.verbose = 2, "log.txt", "yes"
        package.database, package.observatory, package.plotfile = "database", "kpno", ""
        package.identify.cursor, package.autoidentify.cursor = "q", "auto"
        package.dispcor1.change = "no"
        package.dispcor1.setParam("change.p_mode", "h")
        package.reidentify.answer = "NO"
        package.reidentify.setParam("answer.p_mode", "h")
        for used in (package.params, main, package.apscript):
            used.unlearn()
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
            table = case.get("apidtable", "")
            table = table.removesuffix(".fits")
            script = package.apscript
            script.nfind = case.get("fibers", 3)
            script.width = script.t_width = case.get("width", 6.0)
            if task == "do3fiber":
                script.radius, script.order = 6.0, "increasing"
            else:
                script.minsep = script.radius = case.get("minsep", 8.0)
                script.maxsep = case.get("maxsep", 10.0)
            script("flat", references="", apidtable=table, ansfind="YES",
                   ansrecenter="NO", ansresize="YES", ansedit="NO", anstrace="YES",
                   ansfittrace="NO", ansextract="NO", mode="h", Stdout="ap.txt",
                   Stderr="aperr.txt")
            shutil.copy(work / "database" / "apflat", work / "database" / f"apflat{table}.ms")
            more = {} if task == "do3fiber" else {"skyedit": "no"}
            main(redo="no", update="no", splot="no", mode="h", Stdin="a",
                 Stdout="out.txt", Stderr="err.txt", **given, **more)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            with open("err.txt", "a", encoding="utf-8") as fd:
                fd.write(f"ERROR: {error}\n")
        print(name, flush=True)


def collect(folder: Path) -> None:
    import numpy as np
    from astropy.io import fits

    out = {}
    for name, (task, _) in cases.CASES.items():
        work = folder / "results" / name
        case = out[name] = {"images": {}}
        for kind in ("out", "err"):
            path = work / f"{kind}.txt"
            if path.exists() and path.stat().st_size:
                case[kind] = [line for line in path.read_text(encoding="utf-8").splitlines()
                              if re.search(r"refspec|w1 =| - Ap|shift =|ERROR", line)
                              and "/home/" not in line]
        for path in sorted(work.glob("*.fits")):
            if (folder / "fresh" / task / path.name).exists():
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
    (HERE / "dohydra.json").write_text(json.dumps(out, indent=0), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        K, N = map(int, sys.argv[2:4]) if len(sys.argv) > 2 else (0, 1)
        run(Path(sys.argv[1]).resolve(), K, N)
