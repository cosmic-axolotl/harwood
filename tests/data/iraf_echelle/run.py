"""IRAF 2.18's doecslit, dofoe and apscatter, for tests/test_echelle_iraf.py:

    python el_inputs.py <folder>/fresh                                  (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> [K N]       (PyRAF)
    python run.py --collect <folder>                                    (harwood's)

Each case in a folder of its own (K N: the K-th of every N cases). The scripts ask for the
apertures, the traces and the scattered light to be looked at; those answers are made NO in
a copy of them. ecidentify's keys come from a file."""

import base64
import importlib.util
import json
import re
import shutil
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("echelle_cases", HERE / "el_cases.py")
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)
ALL = [(task, name) for task, group in (("doecslit", cases.DOECSLIT), ("dofoe", cases.DOFOE),
                                        ("apscatter", cases.SCATTER)) for name in group]


def said(value):
    return ("yes" if value else "no") if isinstance(value, bool) else value


def run(folder: Path, first: int, every: int) -> None:
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.twodspec(_doprint=0)
    iraf.apextract(_doprint=0)
    iraf.imred(_doprint=0)
    iraf.echelle(_doprint=0)
    package = iraf.echelle
    for name, where in (("sproc", "doecslit"), ("sfluxcal", "doecslit"), ("proc", "dofoe")):
        script = Path(iraf.osfn(f"noao$imred/src/{where}/{name}.cl"))
        text = script.read_text(encoding="utf-8")
        for answer in ("edit", "fittrace", "fitscatter", "fitsmooth"):
            text = re.sub(rf'(\.ans{answer} = )"(yes|YES)"', r'\1"NO"', text)
        text = re.sub(r'(\.ans(?:trace|resize) = )"yes"', r'\1"YES"', text)
        text = text.replace("interactive=yes", "interactive=no")
        patched = folder / f"patched{first}" / f"{name}.cl"
        patched.parent.mkdir(exist_ok=True)
        patched.write_text(text, encoding="utf-8")
        shutil.copy(script.with_suffix(".par"), patched.with_suffix(".par"))
        iraf.task(**{name: str(patched)}, PkgName="echelle", PkgBinary="", Redefine=1)
    for task, name in ALL[first::every]:
        work = folder / "results" / f"{task}-{name}"
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(folder / "fresh", work)
        (work / "database").mkdir()
        iraf.chdir(str(work))
        package.dispaxis, package.logfile, package.verbose = 2, "log.txt", "yes"
        package.database, package.observatory, package.plotfile = "database", "kpno", ""
        for each in ("apscat1", "apscat2", "sparams", "params"):
            getattr(iraf, each).unlearn()
        try:
            if task == "apscatter":
                scatter(iraf, *cases.SCATTER[name])
            else:
                reduce(iraf, package, task, getattr(cases, task.upper())[name], work)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            with open("err.txt", "a", encoding="utf-8") as fd:
                fd.write(f"ERROR: {error}\n")
        print(task, name, flush=True)


def scatter(iraf, frame, case) -> None:
    task = iraf.apscatter
    task.unlearn()
    iraf.apfind.unlearn()
    iraf.apfind.nfind, iraf.apfind.minsep = 3, 5.0
    iraf.apdefault.unlearn()
    iraf.apdefault.lower, iraf.apdefault.upper = -3.0, 3.0
    given = {}
    for key, value in case.items():
        if key[-1] in "12":
            getattr(iraf, f"apscat{key[-1]}").setParam(key[:-1], said(value))
        else:
            given[key] = said(value)
    iraf.apextract.dispaxis = 1 if frame == "turned" else 2
    iraf.apextract.database = "database"
    task(frame, "clean", scatter="light", interactive="no", mode="h", Stdout="out.txt",
         Stderr="err.txt", **given)


def reduce(iraf, package, task, case, work) -> None:
    cursor, answers = cases.keys(case)
    (work / "q").write_text(cursor, encoding="utf-8")
    (work / "a").write_text(answers, encoding="utf-8")
    iraf.ecidentify.cursor = "q"
    iraf.dispcor1.change = "no"
    iraf.dispcor1.setParam("change.p_mode", "h")
    pset = package.sparams if task == "doecslit" else package.params
    one = getattr(package, task)
    one.unlearn()
    getattr(package, "apslitproc" if task == "doecslit" else "apscript").unlearn()
    pset.coordlist = "noao$artdata/mkexamples/ecthorium.dat"
    if task == "doecslit":
        pset.s_interact = "no"
        package.extinction = "onedstds$kpnoextinct.dat"
        package.caldir = case.get("caldir", "")
        iraf.standard.star_name = case.get("star_name", "")
        iraf.standard.setParam("star_name.p_mode", "h")
    given = {}
    for key, value in case.items():
        if key in cases.OWN:
            given[key] = said(value)
        elif key not in ("caldir", "star_name"):
            pset.setParam(key, said(value))
    one(redo="no", update="no", batch="no", listonly="no", mode="h", Stdin="a",
        Stdout="out.txt", Stderr="err.txt", **given)


def collect(folder: Path) -> None:
    import numpy as np
    from astropy.io import fits

    out = {}
    for task, name in ALL:
        work = folder / "results" / f"{task}-{name}"
        case = out[f"{task}-{name}"] = {"images": {}}
        for kind in ("out", "err"):
            path = work / f"{kind}.txt"
            if path.exists() and path.stat().st_size:
                case[kind] = [line for line in path.read_text(encoding="utf-8").splitlines()
                              if re.search(r"refspec|w1 =|\d/\d|ERROR", line)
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
                "specs": [m.split() for m in re.findall(r'spec\d+ = "([^"]*)"', wat)],
                "data": base64.b64encode(zlib.compress(raw.tobytes(), 9)).decode()}
    (HERE / "echelle.json").write_text(json.dumps(out, indent=0), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        K, N = map(int, sys.argv[2:4]) if len(sys.argv) > 2 else (0, 1)
        run(Path(sys.argv[1]).resolve(), K, N)
