"""IRAF 2.18's artdata spectra, headers and galaxies, for tests/test_artspec_iraf.py.

    HOME=<a scratch folder> python3 run.py <work> [group ...]     (the one with PyRAF)
    python run.py --collect <work>      (harwood's: to artspec.npz and artspec.json)

mkexamples runs in IRAF's own cl: PyRAF does not take a script from a file.
"""

import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import artspec_cases as cases

GROUPS = ("mk1dspec", "mk2dspec", "mkechelle", "gratings", "mkheader", "gallist")


def inputs(iraf, folder):
    folder.mkdir(parents=True)
    iraf.chdir(str(folder))
    for name, text in cases.FILES.items():
        (folder / name).write_text(text)
    iraf.mk1dspec("one", ncols=100, nlines=10, header="", mode="h")
    iraf.mk1dspec("two", ncols=90, temperature=8000, header="", mode="h")
    iraf.mk1dspec("old1", ncols=110, wstart=4000, wend=6000, comments="no", mode="h")
    iraf.mk1dspec("old2", ncols=110, naps=2, ap=1, wstart=4000, wend=5000, comments="no",
                  mode="h")
    iraf.mk2dspec("old3", ncols=64, nlines=70, models="models.txt", comments="no", mode="h")
    small = dict(cases.EC, comments="no", clobber="yes", mode="h")
    iraf.mkechelle("ec2d", **small)
    iraf.mkechelle("ec1d", profile="extracted", **small)


def sessions(work, wanted):
    from pyraf import iraf

    iraf.noao(_doprint=0)
    iraf.artdata(_doprint=0)
    for task in ("artdata", "mk1dspec", "mk2dspec", "mkechelle", "mkheader", "gallist"):
        iraf.unlearn(task)
    fresh = work / "fresh"
    shutil.rmtree(fresh, ignore_errors=True)
    inputs(iraf, fresh)
    for group in wanted or GROUPS:
        for name, given in getattr(cases, group.upper()).items():
            here = work / f"{group}_{name}"
            shutil.rmtree(here, ignore_errors=True)
            shutil.copytree(fresh, here)
            iraf.chdir(str(here))
            given = {k: iraf.INDEF if v is None else v for k, v in given.items()}
            source = given.pop("input", "new")
            iraf.artdata.nxsub = given.pop("nxsub", 10)
            iraf.artdata.dynrange = given.pop("dynrange", 100000.0)
            out, task = io.StringIO(), getattr(iraf, "mkechelle" if group == "gratings"
                                               else group)
            if group == "mkechelle":
                given["clobber"] = "yes"
            if group == "gratings":
                given.update(make="no", list="yes")
            if group == "gallist":
                source, given["interactive"] = "out.txt", "no"
            said = ""
            try:
                task(source, Stdout=out, Stderr=out, mode="h", **given)
            except Exception as error:  # noqa: BLE001
                said = re.sub(r"\s+", " ", str(error))
            (here / "said.json").write_text(json.dumps([out.getvalue(), said]))
            print("@", group, name, said[-120:] or "ok", flush=True)


def examples(work):
    here = work / "examples"
    shutil.rmtree(here, ignore_errors=True)
    here.mkdir(parents=True)
    script = ["noao", "artdata"]
    for name in cases.EXAMPLES:
        script.append(f'mkexamples ("{name}", "{name}", oseed=2, nseed=3, mode="h")')
    (here / "go.cl").write_text("\n".join([*script, "logout"]) + "\n")
    with (here / "go.cl").open() as stdin, (here / "said").open("w") as said:
        subprocess.run(["irafcl"], cwd=here, stdin=stdin, stdout=said, stderr=said,
                       check=False, timeout=110)


def _date_free(text):
    return re.sub(r"# \w{3} \d\d:\d\d:\d\d \d\d-\w{3}-\d{4}", "# DATE", text)


def _header(path):
    raw, cards = path.read_bytes(), []
    for i in range(0, len(raw), 80):
        card = raw[i:i + 80].decode("latin1").rstrip()
        if card == "END":
            return [_date_free(c) for c in cards
                    if not c.startswith(("DATE    ", "IRAF-TLM", "ORIGIN"))]
        cards.append(card)
    return cards


def collect(work):
    import numpy as np
    from astropy.io import fits

    pixels, told = {}, {}
    for group in GROUPS:
        for name, given in getattr(cases, group.upper()).items():
            here, key = work / f"{group}_{name}", f"{group}_{name}"
            out, said = json.loads((here / "said.json").read_text())
            told[key] = {"out": out, "error": said}
            if group == "gallist":
                told[key]["text"] = _date_free((here / "out.txt").read_text())
            if (here / "made.txt").exists():
                told[key]["lines"] = (here / "made.txt").read_text()
            if group in ("gratings", "gallist"):
                continue
            targets = [given["output"]] if "output" in given else \
                given.get("input", "new").split(",")
            told[key]["headers"] = [_header(here / f"{t}.fits") for t in targets]
            if group != "mkheader":
                pixels[key] = np.asarray(fits.getdata(here / f"{targets[0]}.fits"), "f4")
    for name in ("one", "two", "old1", "old2", "old3", "ec2d", "ec1d"):
        pixels[name] = np.asarray(fits.getdata(work / "fresh" / f"{name}.fits"), "f4")
        told[name] = {"headers": [_header(work / "fresh" / f"{name}.fits")]}
    for name in cases.EXAMPLES:
        path = work / "examples" / f"{name}.fits"
        data = np.asarray(fits.getdata(path), "f4")
        # a pixel in 53, and what they all add up to
        pixels[f"example_{name}"] = data.ravel()[::53]
        told[f"example_{name}"] = {"shape": list(data.shape), "headers": [_header(path)],
                                   "sum": float(data.astype(float).sum())}
    folder = Path(__file__).parent
    np.savez_compressed(folder / "artspec.npz", **pixels)
    (folder / "artspec.json").write_text(json.dumps(told, indent=0) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]).resolve())
    elif sys.argv[2:] == ["examples"]:
        examples(Path(sys.argv[1]).resolve())
    else:
        sessions(Path(sys.argv[1]).resolve(), sys.argv[2:])
