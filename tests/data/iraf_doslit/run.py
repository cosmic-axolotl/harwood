"""IRAF 2.18's doslit, for tests/test_doslit_iraf.py:

    python ds_inputs.py <folder>/fresh                                  (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> [K N]       (PyRAF)
    python run.py --collect <folder>                                    (harwood's)

Each case in a folder of its own (K N: the K-th of every N cases); quicklook, with the cursor
read from a file, so that nothing is asked."""

import base64
import importlib.util
import json
import re
import shutil
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("doslit_cases", HERE / "ds_cases.py")
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)


def said(value):
    return ("yes" if value else "no") if isinstance(value, bool) else value


def run(folder: Path, first: int, every: int) -> None:
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.imred(_doprint=0)
    iraf.specred(_doprint=0)
    for name, calls in list(cases.CASES.items())[first::every]:
        work = folder / "results" / name
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(folder / "fresh", work)
        iraf.chdir(str(work))
        (work / "table").write_text(cases.TABLE, encoding="utf-8")
        (work / "q").write_text("0 0 1 q\n" * 9, encoding="utf-8")
        (work / "a").write_text("no\n" * 3 + "hz44\n" * 2 + "no\n" * 9, encoding="utf-8")
        package = iraf.specred
        package.dispaxis, package.logfile, package.verbose = 2, "log.txt", "yes"
        package.database, package.observatory, package.plotfile = "database", "kpno", ""
        package.caldir = "onedstds$spec50cal/"
        package.extinction = "onedstds$kpnoextinct.dat"
        for task in (iraf.autoidentify, iraf.sensfunc, iraf.identify):
            task.cursor = "q"
        iraf.dispcor1.change = "no"
        iraf.dispcor1.setParam("change.p_mode", "h")
        iraf.standard.star_name = "hz44"
        iraf.standard.setParam("star_name.p_mode", "h")
        for call in calls:
            for said_ in ("out.txt", "err.txt"):
                (work / said_).unlink(missing_ok=True)
            iraf.specred.sparams.unlearn()
            iraf.doslit.unlearn()
            given = {"readnoise": "rdnoise", "gain": "gain"}
            for key, value in call.items():
                if key in ("star_name", "observatory"):
                    continue
                if key in cases.SPARAMS:
                    iraf.specred.sparams.setParam(key, said(value))
                else:
                    given[key] = str(value) if key in ("crval", "cdelt") else said(value)
            try:
                iraf.doslit(quicklook="yes", mode="h", Stdin="a", Stdout="out.txt",
                            Stderr="err.txt", **given)
            except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
                with open("err.txt", "a", encoding="utf-8") as fd:
                    fd.write(f"ERROR: {error}\n")
        print(name, flush=True)


def collect(folder: Path) -> None:
    import numpy as np
    from astropy.io import fits

    out = {}
    for name in cases.CASES:
        work = folder / "results" / name
        case = out[name] = {"images": {}, "records": sorted(
            path.name for path in (work / "database").glob("id*"))}
        for kind in ("out", "err"):
            path = work / f"{kind}.txt"
            if path.exists() and path.stat().st_size:
                case[kind] = [line for line in path.read_text(encoding="utf-8").splitlines()
                              if re.search(r"refspec|w1 =| - Ap|rror|ERROR|not found", line)]
        for path in sorted([*work.glob("*.ms.fits"), *work.glob("sens.fits")]):
            with fits.open(path) as hdul:
                raw, head = np.asarray(hdul[0].data, np.float32), hdul[0].header
            case["images"][path.name] = {
                "shape": list(raw.shape), "crval": head.get("CRVAL1"), "cd": head.get("CD1_1"),
                "log": head.get("DC-FLAG"), "airmass": head.get("AIRMASS"),
                "refspec": [str(head[k]) for k in ("DCLOG1", "DCLOG2") if k in head],
                "apnum": head.get("APNUM1"),
                "data": base64.b64encode(zlib.compress(raw.tobytes(), 9)).decode()}
    (HERE / "doslit.json").write_text(json.dumps(out, indent=0), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        K, N = map(int, sys.argv[2:4]) if len(sys.argv) > 2 else (0, 1)
        run(Path(sys.argv[1]).resolve(), K, N)
