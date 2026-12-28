"""ccmap against IRAF 2.18 through PyRAF: tests/data/iraf_ccmap, lists made
from a distorted gnomonic field (hours, degrees, radians, galactic, reordered
columns, junk lines, outliers), fitted in every geometry and function, with
tan, sin, arc, car, lin and tnx (with and without distortion, from a
projection file too), the reference point from the positions, given, given in
another system, read from the image's keywords and tweaked, lists fitted
together and apart; iraf/ holds what IRAF printed (.out), the database (.db,
its time line aside), the results (.res) and the headers it wrote (.fits)."""

import importlib.util
import shutil
from pathlib import Path

import pytest
from astropy.io import fits

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_ccmap"
_spec = importlib.util.spec_from_file_location("ccmap_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)
_near = importlib.util.spec_from_file_location("near", Path(__file__).parent / "near.py")
near = importlib.util.module_from_spec(_near)
_near.loader.exec_module(near)
SKIP = {"DATE", "IRAF-TLM", "ORIGIN", "EXTEND", "SIMPLE", "BITPIX", "NAXIS", "NAXIS1",
        "NAXIS2", ""}


def _cards(path):
    return [c.image for c in fits.getheader(path).cards if c.keyword not in SKIP]


def _db(path):
    if not Path(path).exists():
        return None
    return [s for s in Path(path).read_text().splitlines() if not s.startswith("# ")]


def _run(tag):
    inputs, imgs, kw = _cases.CASES[tag]
    kw = {k: (v == "yes") if v in ("yes", "no") else v for k, v in kw.items()}
    names = []
    for i, im in enumerate(imgs):
        out = f"iraf/{tag}.fits" if len(imgs) == 1 else f"iraf/{tag}_{i}.fits"
        shutil.copy(f"{im}.fits", out)
        names.append(out)
    kw.setdefault("results", f"iraf/{tag}.res")
    for key in ("results", "solutions", "xref", "yref", "lngref", "latref"):
        if key in kw:
            kw[key] = kw[key].split(",")
    return get_task("ccmap").run(dict(input=inputs, database=f"iraf/{tag}.db",
                                      images=names, **kw)), names


@pytest.mark.parametrize("tag", list(_cases.CASES))
def test_ccmap_is_iraf_s(tag, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for f in REF.iterdir():
        if f.is_file():
            shutil.copy(f, f.name)
    Path("iraf").mkdir()
    r, names = _run(tag)
    printed = "".join(s + "\n" for s in (r.stdout or [])).replace("\\", "/")
    near.same(printed, (REF / "iraf" / f"{tag}.out").read_text())
    near.same(_db(f"iraf/{tag}.db"), _db(REF / "iraf" / f"{tag}.db"))
    given = _cases.CASES[tag][2].get("results", f"iraf/{tag}.res")
    for res in given.split(","):
        if res == "STDOUT":
            continue
        if not (REF / res).exists():          # IRAF lost it: left open
            assert not Path(res).exists(), res
            continue
        near.same(Path(res).read_text().replace("\\", "/"), (REF / res).read_text(), res)
    for name in names:
        near.same(_cards(name), _cards(REF / name), name)
