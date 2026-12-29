"""IRAF 2.18's flat1d, normalize, normflat and darksub, for tests/test_generic_iraf.py:

    python ge_inputs.py <folder>/fresh                                  (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> [K N]       (PyRAF)
    python run.py --collect <folder>                                    (harwood's)

Each case in a folder of its own (K N: the K-th of every N cases, to run several at a time);
the last step writes generic.json: what each printed, its log, and the images it wrote.

IRAF 2.18's normalize and normflat stop with their own default, sample_section="[]", which its
imstatistics no longer reads ("unknown expression type"): the cases without one say "[*,*]"."""

import base64
import importlib.util
import json
import shutil
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("generic_cases", HERE / "ge_cases.py")
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)


def run(folder: Path, first: int, every: int) -> None:
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.imred(_doprint=0)
    iraf.generic(_doprint=0)
    for name, (task, params) in list(cases.CASES.items())[first::every]:
        work = folder / "results" / name
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(folder / "fresh", work)
        iraf.chdir(str(work))
        command = getattr(iraf, task)
        command.unlearn()
        given = {k: ("yes" if v else "no") if isinstance(v, bool) else v
                 for k, v in params.items()}
        if task in ("normalize", "normflat"):
            given.setdefault("sample_section", "[*,*]")
        try:
            command(mode="h", Stdout="out.txt", Stderr="err.txt", **given)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            with open("err.txt", "a", encoding="utf-8") as fd:
                fd.write(f"ERROR: {error}\n")


def collect(folder: Path) -> None:
    import numpy as np
    from astropy.io import fits

    out = {}
    for name in cases.CASES:
        work, case = folder / "results" / name, {"images": {}}
        out[name] = case
        for kind in ("out", "err", "log"):
            path = work / f"{kind}.txt"
            case[kind] = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        for path in sorted(work.glob("*.fits")):
            fresh = folder / "fresh" / path.name
            if fresh.exists() and fresh.read_bytes() == path.read_bytes():
                continue
            with fits.open(path, do_not_scale_image_data=True) as hdul:
                raw, head = np.ascontiguousarray(hdul[0].data), hdul[0].header
                case["images"][path.name] = {
                    "bitpix": head["BITPIX"], "bzero": head.get("BZERO"),
                    "shape": list(raw.shape), "ccdmean": head.get("CCDMEAN"),
                    "data": base64.b64encode(zlib.compress(raw.tobytes(), 9)).decode()}
    (HERE / "generic.json").write_text(json.dumps(out, indent=0), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        K, N = map(int, sys.argv[2:4]) if len(sys.argv) > 2 else (0, 1)
        run(Path(sys.argv[1]).resolve(), K, N)
