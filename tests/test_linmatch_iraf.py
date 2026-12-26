"""linmatch (core.linmatch) against IRAF 2.18's, case by case.

tests/data/iraf_linmatch: a 120x120 field on a tilted sky and copies of it
scaled and offset (one in short, one shifted, one saturated), 1-D spectra,
regions and centres files, a shifts file and photometry files (mk.py);
cases.py the calls -- mean, median, mode and fit, numbers, bzero algorithms
other than bscale's, sections with steps, grids, 'x y,' centres, gains and
readout noises as numbers and keywords, datamin and datamax, shifts, regions
off the input, rejection of pixels and of regions, photometry, the database
read back (both formats), records, two references, 1-D. iraf/ holds what
IRAF printed and wrote (runiraf.py); of the scaled images, outputs.json keeps
a digest (digest.py). Every line and every pixel must be IRAF's.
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

from harwood.tasks.immatch import Linmatch, LinmatchParams

LM = Path(__file__).parent / "data" / "iraf_linmatch"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CASES = _load(LM / "cases.py", "linmatch_cases").CASES
OUTPUTS = json.loads((LM / "iraf" / "outputs.json").read_text())


def _time(text):
    return re.sub(r"^# .*\d\d:\d\d:\d\d.*$", "# TIME", text, flags=re.M)


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    d = tmp_path_factory.mktemp("linmatch")
    for f in LM.iterdir():
        if f.suffix in (".fits", ".txt"):
            shutil.copy(f, d / f.name)
    (d / "hw").mkdir()
    return d


def _params(tag):
    ins, refs, regions, kw = CASES[tag][:4]
    seed = CASES[tag][4] if len(CASES[tag]) > 4 else None
    kw = dict(kw)
    db = Path(f"hw/{tag}.db")
    db.unlink(missing_ok=True)
    if seed:
        shutil.copy(LM / "iraf" / f"{seed}.db", db)
    outs = []
    if kw.get("output") == "OUT":
        outs = [f"{tag}_{i}.fits" for i in range(len(ins))]
        kw["output"] = [f"hw/{o}" for o in outs]
    for k in ("databasefmt", "append"):
        if k in kw:
            kw[k] = kw[k] == "yes"
    if "records" in kw:
        kw["records"] = kw["records"].split(",")
    if "shifts" in kw:
        kw["shifts"] = [kw["shifts"]]

    def nm(r):
        return r if (not r or r.endswith(".txt")) else r + ".fits"

    params = LinmatchParams(input=[i + ".fits" for i in ins], reference=[nm(r) for r in refs],
                            regions=regions, lintransform=db, **kw)
    return params, db, outs, seed


@pytest.mark.parametrize("tag", list(CASES))
def test_linmatch_is_iraf(tag, work, monkeypatch):
    monkeypatch.chdir(work)
    params, db, outs, seed = _params(tag)
    exc = LM / "iraf" / f"{tag}.exc"
    if exc.exists():
        with pytest.raises(Exception, match=re.escape(exc.read_text().split('"')[1])):
            Linmatch().execute(params)
        return
    result = Linmatch().execute(params)
    stdout = "".join(s + "\n" for s in result.stdout or []).replace("\\", "/")
    assert stdout == (LM / "iraf" / f"{tag}.out").read_text().replace("iraf/", "hw/")
    stderr = "".join(w.message + "\n" for w in result.warnings)
    assert stderr == (LM / "iraf" / f"{tag}.err").read_text()
    ref = LM / "iraf" / f"{tag}.db"
    if ref.exists() and not seed:
        assert _time(db.read_text()) == _time(ref.read_text())
    for o in outs:
        want = OUTPUTS[o]
        d = fits.getdata(Path("hw") / o)
        assert d.dtype.kind == want["kind"] and d.dtype.itemsize == want["itemsize"]
        digest = hashlib.sha256(np.asarray(d, dtype=">f8").tobytes()).hexdigest()
        assert digest == want["sha256"], f"{o}: pixels differ from IRAF's"


def test_interactive_is_refused():
    with pytest.raises(ValueError, match="interactive"):
        LinmatchParams(input=["a"], reference=["b"], regions="grid 2 2",
                       lintransform="l.db", interactive=True)
