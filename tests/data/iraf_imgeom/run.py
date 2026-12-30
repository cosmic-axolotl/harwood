"""IRAF 2.18's sessions, for tests/test_imgeom_iraf.py.

    python imgeom_inputs.py <work>           (harwood's)
    python3 run.py <work>                (the one with PyRAF)
    python run.py --collect <work>       (harwood's: to sessions.npz and headers.json)
"""

import json
import sys
from pathlib import Path

from imgeom_cases import CASES


def sessions(work, only):
    from pyraf import iraf

    iraf.images(_doprint=0)
    iraf.imgeom(_doprint=0)
    iraf.chdir(str(work))
    for name, (task, image, given) in CASES.items():
        if only and name not in only:
            continue
        iraf.unlearn(task)
        for old in work.glob(f"o_{name}.fits"):
            old.unlink()
        try:
            getattr(iraf, task)(f"{image}.fits", f"o_{name}.fits", mode="h", **given)
            said = "ok"
        except Exception as error:  # noqa: BLE001
            said = str(error).replace("\n", " ")[-300:]
        print("@", name, said, flush=True)


def collect(work):
    import numpy as np
    from astropy.io import fits

    pixels, headers = {}, {}
    for name in CASES:
        path = work / f"o_{name}.fits"
        if not path.exists():
            print("missing", name)
            continue
        with fits.open(path) as hdus:
            pixels[name] = np.asarray(hdus[0].data)
            headers[name] = {k: v for k, v in hdus[0].header.items()
                             if k[:3] in ("CRP", "CRV", "CD1", "CD2", "CD3", "LTV", "LTM",
                                          "CTY", "WAT", "WCS", "BIT")}
    here = Path(__file__)
    np.savez_compressed(here.with_name("sessions.npz"), **pixels)
    here.with_name("headers.json").write_text(json.dumps(headers, indent=0) + "\n",
                                              encoding="utf-8")
    print(len(pixels), "of", len(CASES))


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        sessions(Path(sys.argv[1]).resolve(), sys.argv[2:])
