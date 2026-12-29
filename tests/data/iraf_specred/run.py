"""IRAF 2.18's skysub and msresp1d, for tests/test_specred_iraf.py:

    python sr_inputs.py <folder>/fresh                                  (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> [K N]       (PyRAF)
    python run.py --collect <folder>                                    (harwood's)

Each case in a folder of its own (K N: the K-th of every N cases, to run several at a time);
the last step writes specred.json: what each printed and the files it left."""

import base64
import importlib.util
import json
import re
import shutil
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("specred_cases", HERE / "sr_cases.py")
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)


def run(folder: Path, first: int, every: int) -> None:
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.imred(_doprint=0)
    iraf.specred(_doprint=0)
    for name, (task, params) in list(cases.CASES.items())[first::every]:
        work = folder / "results" / name
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(folder / "fresh", work)
        iraf.chdir(str(work))
        iraf.specred.logfile = "log.txt"
        iraf.specred.verbose = "yes"
        if name == "ms_few":            # only to be there: few.ms is what is used
            shutil.copy(work / "sky.fits", work / "few.fits")
        extra = {}
        if name.startswith("mx_"):
            for path in work.glob("*.ms.fits"):
                path.unlink()
            iraf.apall.unlearn()
            iraf.apall("flat", interactive="no", mode="h", Stdout="apall.txt",
                       Stderr="apall.txt",
                       **{k: ("yes" if v else "no") if isinstance(v, bool) else v
                          for k, v in cases.APALL.items()})
            (work / "answers").write_text("yes\n" * 9, encoding="utf-8")
            extra = {"Stdin": "answers"}
        command = getattr(iraf, task)
        command.unlearn()
        given = {k: ("yes" if v else "no") if isinstance(v, bool) else v
                 for k, v in params.items()}
        try:
            command(mode="h", Stdout="out.txt", Stderr="err.txt", **extra, **given)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            with open("err.txt", "a", encoding="utf-8") as fd:
                fd.write(f"ERROR: {error}\n")
        print(name, flush=True)


def collect(folder: Path) -> None:
    import numpy as np
    from astropy.io import fits

    out = {}
    for name in cases.CASES:
        work, case = folder / "results" / name, {"images": {}}
        out[name] = case
        for kind in ("out", "err", "log"):
            path = work / f"{kind}.txt"
            if path.exists() and path.stat().st_size:
                case[kind] = path.read_text(encoding="utf-8").splitlines()
        for path in sorted(work.glob("*.fits")):
            fresh = folder / "fresh" / path.name
            if fresh.exists() and fresh.read_bytes() == path.read_bytes():
                continue
            with fits.open(path) as hdul:
                raw, head = np.asarray(hdul[0].data, np.float32), hdul[0].header
            wat = "".join(str(head[k]).ljust(68) for k in sorted(head)
                          if k.startswith("WAT2_"))
            case["images"][path.name] = {
                "shape": list(raw.shape), "ncombine": head.get("NCOMBINE"),
                "aps": [head[f"APNUM{i}"].split()[:2] for i in range(1, 99)
                        if f"APNUM{i}" in head],
                "specs": [m.split() for m in re.findall(r'spec\d+ = "([^"]*)"', wat)],
                "data": base64.b64encode(zlib.compress(raw.tobytes(), 9)).decode()}
    (HERE / "specred.json").write_text(json.dumps(out, indent=0), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        K, N = map(int, sys.argv[2:4]) if len(sys.argv) > 2 else (0, 1)
        run(Path(sys.argv[1]).resolve(), K, N)
