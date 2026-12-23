"""IRAF 2.18's imjoin and im3dtran, for tests/test_imjoin_iraf.py:

    python ij_inputs.py <folder>/fresh                                  (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder>             (PyRAF)
    python run.py --collect <folder>                                    (harwood's)

Each case in a folder of its own; the last step writes imjoin.json: what it printed, and
each image's type, pixels and world system."""

import base64
import contextlib
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ij_cases import CASES  # noqa: E402

#: The keywords of the world system, and the title.
WCS = re.compile(r"^(OBJECT|WCSDIM|CTYPE\d|CRVAL\d|CRPIX\d|CDELT\d|CD\d_\d|LTV\d|LTM\d_\d|"
                 r"WAT\d_\d+|WAXMAP\d+)$")


def stored(path) -> dict:
    """An image as IRAF or harwood wrote it."""
    import numpy as np
    from astropy.io import fits

    with fits.open(path, do_not_scale_image_data=True, memmap=False) as hdul:
        raw, header = np.ascontiguousarray(hdul[0].data), hdul[0].header
        return {"bitpix": header["BITPIX"], "bzero": header.get("BZERO"),
                "shape": list(raw.shape),
                "data": base64.b64encode(
                    raw.astype(raw.dtype.newbyteorder(">")).tobytes()).decode(),
                "header": {k: v for k, v in header.items() if WCS.match(k)}}


def run(folder: Path) -> None:
    from pyraf import iraf

    iraf.images(_doprint=0)
    for name, (task, params) in CASES.items():
        work = folder / "results" / name
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(folder / "fresh", work)
        iraf.chdir(str(work))
        iraf.unlearn(task)
        params = {k: ("yes" if v else "no") if isinstance(v, bool) else v
                  for k, v in params.items()}
        try:
            getattr(iraf, task)(Stdout="out.txt", Stderr="err.txt", mode="h", **params)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            with open("err.txt", "a", encoding="utf-8") as fd:
                fd.write(f"ERROR: {error}\n")


def collect(folder: Path) -> None:
    out = {}
    for name in CASES:
        work = folder / "results" / name
        said = [(work / f).read_text(encoding="utf-8").splitlines()
                if (work / f).exists() else [] for f in ("out.txt", "err.txt")]
        out[name] = {"out": said[0], "err": said[1],
                     "images": {}}
        for path in (work / "o.fits", work / "o2.fits"):
            with contextlib.suppress(OSError):  # none, or the stub a task that stopped left
                out[name]["images"][path.stem] = stored(path)
    (HERE / "imjoin.json").write_text(json.dumps(out, indent=0), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        run(Path(sys.argv[1]).resolve())
