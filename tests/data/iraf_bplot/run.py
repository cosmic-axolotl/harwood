"""IRAF 2.18's bplot, for tests/test_bplot_iraf.py:

    python run.py --inputs <folder>                                     (harwood's)
    HOME=<scratch with .iraf/uparm> python3 run.py <folder> <results>   (PyRAF)
    python run.py --collect <results>                                   (harwood's)

Each case in a process of its own, on a fresh copy of the inputs, bplot and splot unlearned,
the graphics to stdvdm (uparm$vdm); HOME copied for each, so that four run at a time. The last
step writes bplot.json: what it printed, splot.log, the spectra written, and each frame's
window, title and texts."""

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLOT = HERE.parent / "iraf_splot"
sys.path.insert(0, str(HERE))
from bp_cases import CASES  # noqa: E402


def inputs(where: Path) -> None:
    import numpy as np
    from astropy.io import fits

    sys.path.insert(0, str(SPLOT))
    from sp_inputs import write

    write(where)
    shutil.copy(SPLOT / "lines.dat", where / "lines.dat")
    with fits.open(where / "ms.fits") as hdul:
        data, header = hdul[0].data, hdul[0].header
        header["WCSDIM"] = 3
        header["CTYPE3"], header["CD3_3"], header["LTM3_3"] = "LINEAR", 1.0, 1.0
        header["WAT3_001"] = "wtype=linear"
        fits.writeto(where / "cube.fits", np.array([data, data / 2]), header, overwrite=True)


def one(case: str) -> None:
    from pyraf import iraf

    images, params, hidden, cursors = CASES[case]
    iraf.noao(_doprint=0)
    iraf.onedspec(_doprint=0)
    iraf.unlearn("splot")
    iraf.unlearn("bplot")
    hidden = dict(hidden)
    iraf.onedspec.nsum = str(hidden.pop("nsum", 1))
    iraf.onedspec.dispaxis = 1
    for name, value in hidden.items():
        setattr(iraf.splot, name, value)
    params = dict(params)
    if cursors:
        params["cursor"] = ",".join(f"cur{i}" for i in range(len(cursors)))
    vdm = Path(iraf.osfn("uparm$")) / "vdm"
    vdm.unlink(missing_ok=True)
    try:
        iraf.bplot(images, graphics="stdvdm", Stdout="out.txt", Stderr="err.txt", **params)
    except Exception as error:  # noqa: BLE001 -- IRAF's refusal is a result
        with open("err.txt", "a", encoding="utf-8") as fd:
            fd.write(f"ERROR: {error}\n")
    if vdm.exists():
        shutil.copy(vdm, "graph.vdm")


def run(fresh: Path, results: Path, home: Path, case: str) -> str:
    work = results / case
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(fresh, work / "run")
    shutil.copytree(home, work / "home")
    for i, text in enumerate(CASES[case][3] or []):
        (work / "run" / f"cur{i}").write_text(text, encoding="utf-8")
    env = {**os.environ, "HOME": str(work / "home")}
    try:
        done = subprocess.run([sys.executable, str(HERE / "run.py"), "--one", case],
                              cwd=work / "run", stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=60, env=env)
    except subprocess.TimeoutExpired:
        return f"{case} timed out"
    (work / "process.txt").write_text(done.stdout + done.stderr, encoding="utf-8")
    return f"{case} {done.returncode}"


def collect(results: Path) -> None:
    import base64

    import numpy as np
    from astropy.io import fits

    out = {}
    for case in CASES:
        work = results / case / "run"
        read = lambda p: p.read_text(encoding="utf-8") if p.exists() else ""  # noqa: E731
        entry = {"out": read(work / "out.txt"), "err": read(work / "err.txt")}
        log = work / "splot.log"
        entry["log"] = read(log).splitlines() if log.exists() else None
        entry["written"] = {}
        for path in sorted(work.glob("*.fits")):
            fresh = results.parent / "fresh" / path.name
            if fresh.exists() and fresh.read_bytes() == path.read_bytes():
                continue
            data = np.asarray(fits.getdata(path)).astype(">f4")
            entry["written"][path.name] = {"shape": list(data.shape),
                                           "data": base64.b64encode(data.tobytes()).decode()}
        entry["frames"] = []
        if (work / "graph.vdm").exists():
            subprocess.run([sys.executable,
                            str(HERE.parent / "iraf_photcal" / "decode_gki.py"),
                            str(work / "graph.vdm"), "--everything"], check=True,
                           stdout=subprocess.DEVNULL)
            frames = json.loads(read(work / "graph.json"))
            entry["frames"] = [{"window": f["windows"][0][:4] if f["windows"] else None,
                                "text": f["text"], "lines": len(f["lines"])} for f in frames]
        out[case] = entry
    (HERE / "bplot.json").write_text(json.dumps(out, indent=0), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        one(sys.argv[2])
    elif sys.argv[1] == "--inputs":
        inputs(Path(sys.argv[2]).resolve())
    elif sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    else:
        folder, target = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
        with ThreadPoolExecutor(4) as pool:
            for said in pool.map(lambda c: run(folder, target, Path.home(), c), CASES):
                print(said, flush=True)
