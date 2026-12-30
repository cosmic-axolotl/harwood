"""IRAF 2.18's sessions, for tests/test_mkillum_iraf.py.

    python mi_inputs.py <work>/fresh          (harwood's)
    python3 run.py <work>                     (the one with PyRAF)
    python run.py --collect <work>            (harwood's: to mkillum.npz)
"""

import shutil
import sys
from pathlib import Path

from mi_cases import CASES

OFF = ("fixpix", "overscan", "trim", "zerocor", "darkcor", "flatcor", "illumcor",
       "fringecor", "readcor", "scancor")


def sessions(work):
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.imred(_doprint=0)
    iraf.ccdred(_doprint=0)
    package = iraf.ccdred
    for name, (task, image, own, proc) in CASES.items():
        folder = work / name
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(work / "fresh", folder)
        iraf.chdir(str(folder))
        package.instrument, package.pixeltype, package.verbose = "", "real real", "no"
        package.logfile, package.plotfile, package.backup = "log.txt", "", ""
        package.ssfile = "subsets"
        iraf.flprcache()
        command = getattr(package, task)
        command.unlearn()
        # ccdproc's go with the call: what is set in the pset, the task sees a call late.
        given = dict.fromkeys(OFF, "no") | dict(
            interactive="no", order=1, function="legendre", niterate=1, zero="", dark="",
            flat="", illum="", fringe="", noproc="no", biassec="", trimsec="") | proc | own
        said = ""
        try:
            command(f"{image}.fits", output="out.fits", ccdtype="", mode="h", Stderr="err.txt",
                    **given)
        except Exception as error:  # noqa: BLE001
            said = str(error)[-300:]
        print(name, said.replace("\n", " "), flush=True)


def collect(work):
    import numpy as np
    from astropy.io import fits

    out = {}
    for name in CASES:
        data, header = fits.getdata(work / name / "out.fits", header=True)
        out[name] = data.astype("f4")
        out[f"{name}.type"] = np.array(header["IMAGETYP"])
        log = (work / name / "log.txt").read_text(encoding="utf-8")
        out[f"{name}.log"] = np.array(log)
    np.savez_compressed(Path(__file__).with_name("mkillum.npz"), **out)


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        sessions(Path(sys.argv[1]).resolve())
