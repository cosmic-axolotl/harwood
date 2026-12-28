"""IRAF 2.18's imedit and bpmedit, for tests/test_imedit_iraf.py:

    python ed_inputs.py <folder>/fresh                                  (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> [K N]       (PyRAF)
    python run.py --collect <folder>                                    (harwood's)

Each case in a folder of its own (K N: the K-th of every N cases); the process cache is
flushed before each, for imedit's random numbers go on from one run to the next in the same
process. IRAF 2.18's bpmedit stops with display=no, reading a variable it never set: the bp_
cases run its own script with that variable given a value (its task "bpmfixed"); bp_asis is
the script as it is. The masks are FITS images but in bp_pl: editing a .pl, IRAF 2.18 loses
part of the regions next to the one edited. The last step writes imedit.json: what was
printed, the log, and the type and the pixels of each image written or changed."""

import base64
import json
import shutil
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ed_cases import CASES  # noqa: E402


def stored(path) -> dict:
    """An image as IRAF or harwood wrote it; a .pl as its values."""
    import numpy as np
    from astropy.io import fits

    if str(path).endswith(".pl"):
        from harwood.core import plio

        data = np.asarray(plio.read(path)[0]).astype(np.int32)
        return {"bitpix": 32, "bzero": None, "shape": list(data.shape), "data": data}
    with fits.open(path, do_not_scale_image_data=True, memmap=False) as hdul:
        hdu = next((h for h in hdul if h.data is not None), hdul[0])
        raw, header = np.ascontiguousarray(hdu.data), hdu.header
        return {"bitpix": header["BITPIX"], "bzero": header.get("BZERO"),
                "shape": list(raw.shape), "data": raw}


def run(folder: Path, first: int, every: int) -> None:
    from pyraf import iraf

    iraf.images(_doprint=0)
    iraf.tv(_doprint=0)
    iraf.proto(_doprint=0)
    script = Path(iraf.osfn("tv$imedit/bpmedit.cl")).read_text(encoding="utf-8")
    fixed = folder / f"bpmfixed{first}.cl"
    fixed.write_text(script.replace("procedure bpmedit", "procedure bpmfixed")
                     .replace("    fd = temp\n", '    dispcmd = ""\n    fd = temp\n', 1)
                     .replace("\tfd = temp\n", '\tdispcmd = ""\n\tfd = temp\n', 1),
                     encoding="utf-8")
    iraf.task(bpmfixed=str(fixed))
    for name, (task, params, cursor) in list(CASES.items())[first::every]:
        work = folder / "results" / name
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(folder / "fresh", work)
        iraf.chdir(str(work))
        (work / "cur").write_text("\n".join(cursor) + "\n", encoding="utf-8")
        params = {k: ("yes" if v else "no") if isinstance(v, bool) else v
                  for k, v in params.items()}
        try:
            iraf.imedit.unlearn()
            iraf.bpmedit.unlearn()
            iraf.flprcache()
            if task == "bpmedit" and name != "bp_asis":
                task = "bpmfixed"
                iraf.bpmfixed.unlearn()
            getattr(iraf, task)(cursor="cur", display="no", Stdout="out.txt",
                                Stderr="err.txt", mode="h", **params)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            with open("err.txt", "a", encoding="utf-8") as fd:
                fd.write(f"ERROR: {error}\n")


def collect(folder: Path) -> None:
    out = {}
    fresh = {p.name: p.read_bytes() for p in (folder / "fresh").iterdir()}
    for name in CASES:
        case = out[name] = {"out": [], "err": [], "log": [], "images": {}}
        for path in sorted((folder / "results" / name).iterdir()):
            if path.name in ("out.txt", "err.txt", "log"):
                case[path.stem] = path.read_text(encoding="utf-8",
                                                 errors="replace").splitlines()
            elif path.name == "cur" or path.name.startswith("tmp") \
                    or fresh.get(path.name) == path.read_bytes():
                continue
            elif path.suffix in (".fits", ".pl"):
                try:
                    image = stored(path)
                except OSError:                 # the stub a task that stopped left
                    case["images"][path.name] = None
                    continue
                raw = image["data"].astype(image["data"].dtype.newbyteorder(">"))
                image["data"] = base64.b64encode(zlib.compress(raw.tobytes(), 9)).decode()
                case["images"][path.name] = image
            else:
                case["images"][path.name] = "?"
    (HERE / "imedit.json").write_text(json.dumps(out, indent=0), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        K, N = map(int, sys.argv[2:4]) if len(sys.argv) > 2 else (0, 1)
        run(Path(sys.argv[1]).resolve(), K, N)
