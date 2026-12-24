"""IRAF 2.18's colbias, linebias, lineclean and imsurfit, for tests/test_imfit_iraf.py:

    python if_inputs.py <folder>/fresh                                  (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder>             (PyRAF)
    python run.py --collect <folder>                                    (harwood's)

Each case in a folder of its own; the last step writes imfit.json: what it printed, the log
of the bias tasks, and each image's type, pixels and world system."""

import base64
import contextlib
import io
import json
import re
import shutil
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from if_cases import CASES  # noqa: E402

WCS = re.compile(r"^(OBJECT|CRVAL\d|CRPIX\d|CD\d_\d|LTV\d|LTM\d_\d)$")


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


def run(folder: Path) -> None:
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.imred(_doprint=0)
    iraf.bias(_doprint=0)
    iraf.images(_doprint=0)
    iraf.imfit(_doprint=0)
    for name, (task, image, output, params) in CASES.items():
        work = folder / "results" / name
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(folder / "fresh", work)
        iraf.chdir(str(work))
        iraf.unlearn(task)
        params = {k: ("yes" if v else "no") if isinstance(v, bool) else v
                  for k, v in params.items()}
        cursor, answers = params.pop("_cursor", None), params.pop("_answers", None)
        if task != "imsurfit":
            params["interactive"] = "no" if cursor is None else "yes"
        if cursor is not None:
            (work / "cursor").write_text(cursor, encoding="utf-8")
            params |= {"graphics": "stdvdm", "cursor": str(work / "cursor"),
                       "Stdin": io.StringIO(answers)}
        if task.endswith("bias"):
            params["logfiles"] = "log"
        try:
            getattr(iraf, task)(image, output, Stdout="out.txt", Stderr="err.txt", mode="h",
                                **params)
        except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
            with open("err.txt", "a", encoding="utf-8") as fd:
                fd.write(f"ERROR: {error}\n")


def collect(folder: Path) -> None:
    out = {}
    for name in CASES:
        work = folder / "results" / name
        said = {f: (work / f).read_text(encoding="utf-8").splitlines()
                if (work / f).exists() else [] for f in ("out.txt", "err.txt", "log")}
        out[name] = {"out": said["out.txt"], "err": said["err.txt"], "log": said["log"],
                     "images": {}}
        for path in (work / "o.fits", work / "o2.fits"):
            with contextlib.suppress(OSError):  # none, or the stub a task that stopped left
                image = stored(path)
                raw = image["data"].astype(image["data"].dtype.newbyteorder(">"))
                image["data"] = base64.b64encode(zlib.compress(raw.tobytes(), 9)).decode()
                out[name]["images"][path.stem] = image
    (HERE / "imfit.json").write_text(json.dumps(out, indent=0), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        run(Path(sys.argv[1]).resolve())
