"""IRAF 2.18's astcalc, asthedit, astradius, ccdtime, galactic, gratings and pdm, for
tests/test_astutil2_iraf.py.

    HOME=<a scratch folder> python3 run.py <work> [group ...]     (the one with PyRAF)
    python run.py --collect <work>      (harwood's: to astutil2.json)
"""

import gzip
import io
import json
import re
import shutil
import sys
from pathlib import Path

import astutil2_cases as cases

GROUPS = ("gratings", "galactic", "astcalc", "asthedit", "astradius", "ccdtime", "pdm",
          "pdm_keys")
CARDS = {
    "im1": dict(object="first field", ra="12:30:00.0", dec="-20:00:00", epoch=1950.0,
                exptime=20, count=12, weird="abc 12"),
    "im2": dict(object="second field", ra="12:31:00.0", dec="-20:10:00", epoch=2000.0,
                exptime=45.5, count=-3, weird="1.5"),
    "im3": dict(object="third field", ra="0:30:00.0", dec="20:00:00", exptime=1.5e-3,
                count=7, weird=""),
}


def inputs(iraf, folder):
    folder.mkdir(parents=True)
    iraf.chdir(str(folder))
    for name, cards in CARDS.items():
        iraf.mkpattern(name, ncols=5, nlines=4, pattern="constant", v1=1, header="",
                       title=cards["object"], mode="h")
        for key, value in {**cards, "ut": "3:04:05", "flag": "yes"}.items():
            value = str(value) if value != "" else " "
            iraf.hedit(name, key, f"({value})" if key == "flag" else value, add="yes",
                       verify="no", show="no", update="yes", mode="h")
        iraf.hedit(name, "date-obs", "15/06/87", add="yes", verify="no", show="no",
                   update="yes", mode="h")
    (folder / "table").write_text("alpha 1 2.5\n'be ta' 12:30 abc\n")
    (folder / "table2").write_text("alpha\nbeta\n")
    (folder / "coords").write_text(cases.COORDS)
    (folder / "galcoords").write_text(cases.GALCOORDS)
    for name, text in cases.pdm_files().items():
        (folder / name).write_text(text)


def sessions(work, wanted):
    from pyraf import iraf

    for package in ("noao", "artdata", "astutil", "obsutil"):
        getattr(iraf, package)(_doprint=0)
    fresh = work / "fresh"
    shutil.rmtree(fresh, ignore_errors=True)
    inputs(iraf, fresh)
    for group in wanted or GROUPS:
        for name, given in getattr(cases, group.upper()).items():
            here = work / f"{group}_{name}"
            shutil.rmtree(here, ignore_errors=True)
            shutil.copytree(fresh, here)
            iraf.chdir(str(here))
            task = "pdm" if group == "pdm_keys" else group
            iraf.unlearn(task)
            args = []
            if group == "pdm_keys":
                file, given, keys = given
                (here / "cursor").write_text(keys)
                given = dict(given, cursor="cursor", interactive="yes", device="stdvdm",
                             infiles=file)
            elif group == "pdm":
                given = dict(given, interactive="no", metafile="meta", batchfile="batch",
                             device="stdvdm")
            given = {k: iraf.INDEF if v is None else v for k, v in given.items()}
            if "commands" in given:
                (here / "cmds").write_text(given["commands"])
                given["commands"] = "cmds"
            if given.get("database") == "ctio":
                given["database"] = "ccdtime$ctio.dat"
            for first in ("input", "infiles"):
                if first in given:
                    args.append(given.pop(first))
            given = {k: ("yes" if v else "no") if isinstance(v, bool) else v
                     for k, v in given.items()}
            out, err, said = io.StringIO(), io.StringIO(), ""
            try:
                getattr(iraf, task)(*args, Stdout=out, Stderr=err, mode="h", **given)
            except Exception as error:  # noqa: BLE001
                said = re.sub(r"\s+", " ", str(error))
            (here / "said.json").write_text(json.dumps([out.getvalue(), err.getvalue(), said]))
            print("@", group, name, said[-90:] or "ok", flush=True)


def cards(path):
    raw, found = path.read_bytes(), []
    for i in range(0, len(raw), 80):
        card = raw[i:i + 80].decode("latin1").rstrip()
        if card == "END":
            return [c for c in found if not c.startswith(("DATE    ", "IRAF-TLM", "ORIGIN"))]
        found.append(card)
    return found


def collect(work):
    told = {}
    for group in GROUPS:
        for name in getattr(cases, group.upper()):
            here, key = work / f"{group}_{name}", f"{group}_{name}"
            out, err, said = json.loads((here / "said.json").read_text())
            told[key] = {"out": out, "err": err, "error": said}
            if group in ("astcalc", "asthedit"):
                told[key]["cards"] = {i: cards(here / f"{i}.fits") for i in CARDS}
            for text in ("batch", "vshow.txt", "vshow2.txt", "show.txt"):
                if (here / text).exists():
                    told[key][text] = (here / text).read_text()
    told["fresh"] = {i: cards(work / "fresh" / f"{i}.fits") for i in CARDS}
    here = Path(__file__).parent
    text = json.dumps(told, indent=0, sort_keys=True)
    with gzip.GzipFile(here / "astutil2.json.gz", "wb", mtime=0) as file:
        file.write(text.encode())


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(Path(sys.argv[2]))
    else:
        sessions(Path(sys.argv[1]).absolute(), sys.argv[2:])
