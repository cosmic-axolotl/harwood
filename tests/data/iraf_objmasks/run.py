"""IRAF 2.18's objmasks, findthresh, skysep and skygroup, for tests/test_objmasks_iraf.py:

    python om_inputs.py <folder>/fresh                                  (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> [K N]       (PyRAF)
    python run.py --collect <folder>                                    (harwood's)

Each case in a folder of its own (K N: the K-th of every N cases, to run several at a time);
the last step writes objmasks.json: what each printed, its masks, its maps and its lists."""

import base64
import importlib.util
import json
import shutil
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("objmasks_cases", HERE / "om_cases.py")
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)

HIDDEN = {"exps", "skytype", "fitstep", "fitblk1d", "fithclip", "fitlclip", "fitxorder",
          "fityorder", "blknsubblks", "updatesky", "sigavg", "sigmax", "bpval"}


def run(folder: Path, first: int, every: int) -> None:
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.nproto(_doprint=0)
    for name, (task, params) in list(cases.CASES.items())[first::every]:
        work = folder / "results" / name
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(folder / "fresh", work)
        iraf.chdir(str(work))
        command = getattr(iraf, task)
        command.unlearn()
        iraf.objmasks1.unlearn()
        given = {k: ("yes" if v else "no") if isinstance(v, bool) else v
                 for k, v in params.items()}
        if task == "objmasks":
            for key in HIDDEN & set(given):
                setattr(iraf.objmasks1, key, given.pop(key))
        if task == "skysep":
            given["verbose"] = "yes"
        args = [given.pop("data")] if "data" in given else []
        try:
            command(*args, mode="h", Stdout="out.txt", Stderr="err.txt", **given)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            with open("err.txt", "a", encoding="utf-8") as fd:
                fd.write(f"ERROR: {error}\n")


def collect(folder: Path) -> None:
    import numpy as np
    from astropy.io import fits

    from harwood.core import plio

    def packed(pixels, kind):
        raw = np.asarray(pixels, kind).tobytes()
        return [list(pixels.shape), base64.b64encode(zlib.compress(raw, 9)).decode()]

    out = {}
    for name in cases.CASES:
        work = folder / "results" / name
        case = out[name] = {}
        for kind in ("out", "err"):
            path = work / f"{kind}.txt"
            text = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
            case[kind] = [line for line in text if not line.startswith("ACE:")]
        if (work / "om.pl").exists():
            case["om"] = packed(plio.read(work / "om.pl")[0], ">i4")
        for kind in ("sky", "sig"):
            if (work / f"{kind}.fits").exists():
                with fits.open(work / f"{kind}.fits") as hdul:
                    case[kind] = packed(hdul[0].data, ">f4")
                    case[f"{kind}_wcs"] = {k: hdul[0].header.get(k) for k in (
                        "LTM1_1", "LTM2_2", "LTV1", "LTV2")}
        if name.startswith("gr_"):
            case["files"] = {p.name: p.read_text().splitlines()
                             for p in sorted(work.glob("g*")) if p.suffix != ".fits"}
    (HERE / "objmasks.json").write_text(json.dumps(out, indent=0), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        K, N = map(int, sys.argv[2:4]) if len(sys.argv) > 2 else (0, 1)
        run(Path(sys.argv[1]).resolve(), K, N)
