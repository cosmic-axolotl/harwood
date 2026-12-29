"""IRAF 2.18's iralign, irmatch1d and irmatch2d, for tests/test_iralign_iraf.py:

    python ia_inputs.py <folder>/fresh                                  (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> [K N]       (PyRAF)
    python run.py --collect <folder>                                    (harwood's)

Each case in a folder of its own (K N: the K-th of every N cases, to run several at a time);
the last step writes iralign.json: what it printed, and the type, the pixels and the size of
its image."""

import base64
import importlib.util
import json
import shutil
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("iralign_cases", HERE / "ia_cases.py")
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)


def run(folder: Path, first: int, every: int) -> None:
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.nproto(_doprint=0)
    frames = json.loads((folder / "fresh" / "frames.json").read_text(encoding="utf-8"))

    def call(task, **params):
        command = getattr(iraf, task)
        command.unlearn()
        command(mode="h", **{k: ("yes" if v else "no") if isinstance(v, bool) else v
                             for k, v in params.items()})

    for name, (task, grid, params) in list(cases.CASES.items())[first::every]:
        work = folder / "results" / name
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(folder / "fresh", work)
        iraf.chdir(str(work))
        layout = {k: v for k, v in cases.GRIDS[grid].items() if k != "frames"}
        call("irmosaic", input=frames[grid], output="mo", database="mo.db", Stdout="mo.txt",
             **layout)
        given = dict(xshift=0.0, yshift=0.0) | params
        try:
            call(task, input="mo", output="o", database="mo.db", Stdout="out.txt",
                 Stderr="err.txt", **given)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            with open("err.txt", "a", encoding="utf-8") as fd:
                fd.write(f"ERROR: {error}\n")


def collect(folder: Path) -> None:
    from astropy.io import fits

    out = {}
    for name in cases.CASES:
        work = folder / "results" / name
        case = out[name] = {}
        for kind in ("out", "err"):
            path = work / f"{kind}.txt"
            case[kind] = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        if case["err"] or not (work / "o.fits").exists():
            continue
        with fits.open(work / "o.fits", memmap=False) as hdul:
            data = hdul[0].data
            case["bitpix"], case["shape"] = hdul[0].header["BITPIX"], list(data.shape)
            if name in cases.PIXELS:
                raw = data.astype(data.dtype.newbyteorder(">")).tobytes()
                case["data"] = base64.b64encode(zlib.compress(raw, 9)).decode()
    (HERE / "iralign.json").write_text(json.dumps(out, indent=0), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        K, N = map(int, sys.argv[2:4]) if len(sys.argv) > 2 else (0, 1)
        run(Path(sys.argv[1]).resolve(), K, N)
