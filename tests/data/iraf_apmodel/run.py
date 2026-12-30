"""IRAF 2.18's sessions, for tests/test_apmodel_iraf.py.

    python apmodel_inputs.py <work>      (harwood's)
    HOME=<a scratch folder> python3 run.py <work>    (the one with PyRAF)
    python run.py --collect <work>       (harwood's: to sessions.npz and noise.json)
"""

import json
import shutil
import sys
from pathlib import Path

from apmodel_cases import CASES, FOUND


def sessions(work, only):
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.twodspec(_doprint=0)
    iraf.apextract(_doprint=0)
    iraf.chdir(str(work))
    tasks = ("apall", "apfit", "apnormalize", "apflatten", "apmask", "apnoise", "apdefault",
             "apfit1", "apnorm1", "apflat1", "apnoise1", "apfind", "aptrace", "apresize",
             "aprecenter", "apedit", "apsum", "apall1", "apparams")
    quiet = dict(interactive="no", edit="no", fittrace="no", mode="h")
    for task in tasks:
        iraf.unlearn(task)
    shutil.rmtree("database", ignore_errors=True)
    for frame, n in FOUND.items():
        for axis in (1, 2):
            iraf.apall(f"{frame}{axis}", output="", nfind=n, extract="no", recenter="no",
                       resize="yes", trace="yes", find="yes", **quiet)
    Path("quit.cur").write_text("5 5 1 q\n")
    for name, (task, frame, given) in CASES.items():
        if only and name not in only:
            continue
        for t in tasks:
            iraf.unlearn(t)
        for old in work.glob(f"o_{name}*"):
            old.unlink()
        more = dict(quiet, find="no", recenter="no", resize="no", trace="no")
        if task in ("apnormalize", "apflatten"):
            more["fitspec"] = "no"
        if task == "apnormalize":
            # apnorm1 points at "apnorm", an abbreviation PyRAF does not take
            for key in ("background", "skybox", "weights", "pfit", "clean", "saturation",
                        "readnoise", "gain", "lsigma", "usigma"):
                setattr(iraf.apnorm1, key, given.get(key, getattr(iraf.apnormalize, key)))
        if task == "apmask":
            args = (frame, f"o_{name}.pl")
        elif task == "apnoise":
            args = (frame,)
        else:
            args = (frame, f"o_{name}.fits")
        given = dict(given)
        for key in ("polysep", "polyorder"):
            if key in given:
                setattr(iraf.apfit1, key, given.pop(key))
        try:
            # apfit's difference frees again what the run before it freed, and dies
            iraf.flprcache()
            if task == "apnoise":
                iraf.set(stdgraph="stdplot")
                iraf.apnoise(*args, Stdin="quit.cur", StdoutG=f"o_{name}.gki",
                             **{**more, **given})
            else:
                getattr(iraf, task)(*args, **{**more, **given})
            said = "ok"
        except Exception as error:  # noqa: BLE001
            said = repr(error)[-300:]
        print("@", name, said, flush=True)


def wordless(words):
    """The graph without its texts: IRAF writes who ran it, and where, over each one."""
    kept, i = [], 0
    while i < len(words) - 2:
        code, length = int(words[i + 1]), int(words[i + 2])
        if code in (9, 26):         # polylines and windows
            kept += words[i:i + length].tolist()
        i += length
    return kept


def collect(work):
    import numpy as np
    from astropy.io import fits

    from harwood.core import plio

    pixels, noise = {}, {}
    for name, (task, *_) in CASES.items():
        if task == "apnoise":
            noise[name] = wordless(np.fromfile(work / f"o_{name}.gki", dtype="<i2"))
        elif task == "apmask":
            mask = np.asarray(plio.read(work / f"o_{name}.pl")[0])
            pixels[name] = np.packbits(mask != 0, axis=1)
        else:
            pixels[name] = np.asarray(fits.getdata(work / f"o_{name}.fits"), "f4")
    here = Path(__file__)
    np.savez_compressed(here.with_name("sessions.npz"), **pixels)
    here.with_name("noise.json").write_text(json.dumps(noise) + "\n", encoding="utf-8")
    shutil.rmtree(here.with_name("database"), ignore_errors=True)
    shutil.copytree(work / "database", here.with_name("database"))


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        sessions(Path(sys.argv[1]).resolve(), sys.argv[2:])
