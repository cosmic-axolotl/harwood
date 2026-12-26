"""xregister (core.xregister) against IRAF 2.18's, case by case.

tests/data/iraf_xregister: a 128x128 star field and copies of it moved by
fractions of a pixel (one in short, one with a WCS, two on a tilted sky), and
1-D spectra (mk.py); cases.py the calls -- the three correlations and the
shifts file read back, the four peak functions, the backgrounds with and
without border and rejection, apodization, the Laplacian, sections, grids and
regions files, regions off the image, reference points, lags, the text
format, records, append, the interpolants and boundaries of the shift, even
windows, 1-D. iraf/ holds what IRAF wrote and printed (runiraf.py); of its
shifted images, outputs.json keeps a digest of the pixels and the WCS cards.
Every line and every pixel must be IRAF's.
"""

import hashlib
import importlib.util
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.tasks.immatch import Xregister, XregisterParams

XR = Path(__file__).parent / "data" / "iraf_xregister"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CASES = _load(XR / "cases.py", "xregister_cases").CASES
OUTPUTS = json.loads((XR / "iraf" / "outputs.json").read_text())


def _time(text):
    return re.sub(r"^# .*\d\d:\d\d:\d\d.*$", "# TIME", text, flags=re.M)


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    d = tmp_path_factory.mktemp("xregister")
    for f in XR.iterdir():
        if f.suffix in (".fits", ".txt"):
            shutil.copy(f, d / f.name)
    (d / "hw").mkdir()
    return d


def _run(tag, work, monkeypatch):
    monkeypatch.chdir(work)
    ins, refs, regions, kw, seed = CASES[tag]
    db = Path(f"hw/{tag}.db")
    db.unlink(missing_ok=True)
    if seed:
        shutil.copy(XR / "iraf" / f"{seed}.db", db)
    kw = dict(kw)
    outs = []
    if kw.get("output") == "OUT":
        outs = [f"{tag}_{i}.fits" for i in range(len(ins))]
        kw["output"] = [f"hw/{o}" for o in outs]
    if "records" in kw:
        kw["records"] = kw["records"].split(",")
    if "coords" in kw:
        kw["coords"] = [kw["coords"]]
    for k in ("dxlag", "dylag"):
        if kw.get(k) == "INDEF":
            kw[k] = None
    for k in ("databasefmt", "append"):
        if k in kw:
            kw[k] = kw[k] == "yes"
    params = XregisterParams(input=[i + ".fits" for i in ins],
                             reference=[r + ".fits" for r in refs], regions=regions,
                             shifts=db, **kw)
    return params, db, outs


@pytest.mark.parametrize("tag", list(CASES))
def test_xregister_is_iraf(tag, work, monkeypatch):
    params, db, outs = _run(tag, work, monkeypatch)
    exc = XR / "iraf" / f"{tag}.exc"
    if exc.exists():
        # IRAF stops with an error (the plane background of a 1-D image).
        with pytest.raises(Exception, match=re.escape(
                exc.read_text().split('"')[1])):
            Xregister().execute(params)
        return
    result = Xregister().execute(params)
    stdout = "".join(s + "\n" for s in result.stdout or []).replace("\\", "/")
    assert stdout == (XR / "iraf" / f"{tag}.out").read_text().replace("iraf/", "hw/")
    stderr = "".join(w.message + "\n" for w in result.warnings)
    assert stderr == (XR / "iraf" / f"{tag}.err").read_text()
    ref = XR / "iraf" / f"{tag}.db"
    if ref.exists() and (not CASES[tag][4] or tag == "app"):
        assert _time(db.read_text()) == _time(ref.read_text())
    for o in outs:
        want = OUTPUTS[o]
        h = fits.open(Path("hw") / o)[0]
        assert h.data.dtype.kind == want["kind"] and h.data.dtype.itemsize == want["itemsize"]
        got = hashlib.sha256(np.asarray(h.data, dtype=">f8").tobytes()).hexdigest()
        assert got == want["sha256"], f"{o}: pixels differ from IRAF's"
        for k, v in want["cards"].items():
            assert h.header.get(k) == v, k


def test_interactive_is_refused():
    with pytest.raises(ValueError, match="interactive"):
        XregisterParams(input=["a"], reference=["b"], regions="[1:10,1:10]",
                        shifts="s.db", interactive=True)


def test_existing_shifts_file_is_an_error(work, monkeypatch):
    monkeypatch.chdir(work)
    Path("exists.db").write_text("x\n")
    with pytest.raises(ValueError, match="already exists"):
        Xregister().execute(XregisterParams(input=["in1.fits"], reference=["ref.fits"],
                                            regions="[20:108,20:108]", shifts="exists.db"))
