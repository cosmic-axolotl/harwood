"""IRAF 2.18's sessions, for tests/test_apphot5_iraf.py.

    python ap5_inputs.py <work>          (harwood's)
    python3 run.py <work>                (the one with PyRAF)
    python run.py --collect <work>       (harwood's: to sessions.json)
"""

import json
import sys
from pathlib import Path

from ap5_cases import CASES

PSETS = {
    "datapars": ("scale", "fwhmpsf", "emission", "sigma", "datamin", "datamax", "noise",
                 "ccdread", "gain", "readnoise", "epadu", "exposure", "airmass", "filter",
                 "obstime", "itime"),
    "centerpars": ("calgorithm", "cbox", "maxshift", "minsnratio", "cmaxiter"),
    "fitskypars": ("salgorithm", "annulus", "dannulus", "skyvalue"),
    "photpars": ("weighting", "apertures"),
    "polypars": (),
}


def sessions(work, only):
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.digiphot(_doprint=0)
    iraf.apphot(_doprint=0)
    iraf.chdir(str(work))
    for name, (task, image, given) in CASES.items():
        if only and name not in only:
            continue
        for pset in (*PSETS, task):
            iraf.unlearn(pset)
        own = {}
        for key, value in given.items():
            pset = next((p for p, names in PSETS.items() if key in names), None)
            if key == "zmag":
                pset = "polypars" if task == "polyphot" else "photpars"
            if pset is None:
                own[key] = value
            else:
                getattr(iraf, pset).setParam(key, value)
        for old in work.glob(f"{name}.*"):
            old.unlink()
        if task == "polymark":
            own.update(coords=f"{name}.coo", polygons=f"{name}.out", graphics="", display="")
        else:
            own.update(output=f"{name}.out", interactive=False, verify=False, verbose=False)
        if task == "wphot":
            own["skyfile"] = ""
        try:
            getattr(iraf, task)(f"{image}.fits", mode="h", **own)
            said = "ok"
        except Exception as error:  # noqa: BLE001
            said = str(error).replace("\n", " ")[-300:]
        print(name, said, flush=True)


def collect(work):
    out = {}
    for name in CASES:
        for suffix in ("out", "coo"):
            path = work / f"{name}.{suffix}"
            if path.exists():
                lines = path.read_text(encoding="utf-8").splitlines()
                who = ("#K IRAF ", "#K USER ", "#K HOST ", "#K DATE ", "#K TIME ")
                out[f"{name}.{suffix}"] = [x for x in lines if not x.startswith(who)]
    Path(__file__).with_name("sessions.json").write_text(json.dumps(out, indent=0) + "\n",
                                                         encoding="utf-8")
    print(len(out), "files;", [n for n in CASES if f"{n}.out" not in out], "without one")


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        sessions(Path(sys.argv[1]).resolve(), sys.argv[2:])
