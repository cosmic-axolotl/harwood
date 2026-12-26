"""IRAF 2.18's irlincor, bscale, imtranspose, flatten, irmosaic and mosproc, for
tests/test_irred_iraf.py:

    python ir_inputs.py <folder>/fresh                                  (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> [K N]       (PyRAF)
    python run.py --collect <folder>                                    (harwood's)

Each case in a folder of its own (K N: the K-th of every N cases, to run several at a time);
the last step writes irred.json: what it printed, its text files, and the type, the pixels
and the world system of each image it wrote.

IRAF 2.18's mosproc stops whenever it has to make the sky: it calls imcombine with plfile,
a parameter that imcombine lost. The ms_ cases run its own script without that one word,
and with "time (, >> f)", which PyRAF cannot read, as "time (>> f)" (its task "mosfixed");
ms_asis is the script as it is."""

import base64
import json
import re
import shutil
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ir_cases import CASES  # noqa: E402

WCS = re.compile(r"^(OBJECT|WCSDIM|CTYPE\d|CRVAL\d|CRPIX\d|CD\d_\d|LTV\d|LTM\d_\d)$")


def stored(path) -> dict:
    """An image as IRAF or harwood wrote it."""
    import numpy as np
    from astropy.io import fits

    with fits.open(path, do_not_scale_image_data=True, memmap=False) as hdul:
        hdu = next((h for h in hdul if h.data is not None), hdul[0])
        raw, header = np.ascontiguousarray(hdu.data), hdu.header
        return {"bitpix": header["BITPIX"], "bzero": header.get("BZERO"),
                "shape": list(raw.shape), "data": raw,
                "header": {k: v for k, v in header.items() if WCS.match(k)}}


def run(folder: Path, first: int, every: int) -> None:
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.imred(_doprint=0)
    iraf.irred(_doprint=0)
    iraf.nproto(_doprint=0)
    iraf.images(_doprint=0)
    iraf.imgeom(_doprint=0)
    script = Path(iraf.osfn("irred$mosproc.cl")).read_text(encoding="utf-8")
    fixed = folder / f"mosfixed{first}.cl"
    fixed.write_text(script.replace('plfile="", ', "").replace("time (, >>", "time (>>")
                     .replace("procedure mosproc", "procedure mosfixed"),
                     encoding="utf-8")
    iraf.task(mosfixed=str(fixed))
    for name, (task, params) in list(CASES.items())[first::every]:
        work = folder / "results" / name
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(folder / "fresh", work)
        iraf.chdir(str(work))
        params = {k: ("yes" if v else "no") if isinstance(v, bool) else v
                  for k, v in params.items()}
        try:
            if task == "mosproc" and name != "ms_asis":
                task = "mosfixed"
            command = getattr(iraf, task)
            command.unlearn()
            command(Stdout="out.txt", Stderr="err.txt", mode="h", **params)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            with open("err.txt", "a", encoding="utf-8") as fd:
                fd.write(f"ERROR: {error}\n")


def collect(folder: Path) -> None:
    out = {}
    fresh = {p.name: p.read_bytes() for p in (folder / "fresh").iterdir()}
    for name in CASES:
        case = out[name] = {"out": [], "err": [], "files": {}, "images": {}}
        for path in sorted((folder / "results" / name).iterdir()):
            if path.name in ("out.txt", "err.txt"):
                case[path.stem] = path.read_text(encoding="utf-8").splitlines()
            elif fresh.get(path.name) == path.read_bytes():
                continue
            elif path.suffix == ".fits":
                try:
                    image = stored(path)
                except OSError:                 # the stub a task that stopped left
                    continue
                raw = image["data"].astype(image["data"].dtype.newbyteorder(">"))
                image["data"] = base64.b64encode(zlib.compress(raw.tobytes(), 9)).decode()
                case["images"][path.name] = image
            else:
                case["files"][path.name] = path.read_text(encoding="utf-8").splitlines()
    (HERE / "irred.json").write_text(json.dumps(out, indent=0), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        K, N = map(int, sys.argv[2:4]) if len(sys.argv) > 2 else (0, 1)
        run(Path(sys.argv[1]).resolve(), K, N)
