"""rvreidlines against IRAF 2.18's (noao.rv): tests/data/iraf_rvreidlines holds
what IRAF printed, warned of and logged, and the database it left, for each case
of cases.py on the spectra and reference records inputs.py writes -- the
galaxy's emission lines, a G star's absorption lines, a two-aperture multispec
(with and without a reference for each aperture), a long slit reidentified
line by line and traced, the shift given, found (INDEF) and accumulated, lines
added from a list, records kept or overridden, minsep dropping a feature.
Character for character, the time stamps and the system's name aside."""

from __future__ import annotations

import functools
import importlib.util
import json
import os
import re
import shutil
from pathlib import Path

import pytest

from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_rvreidlines"


def _load(stem):
    # by path, under a name of its own: iraf_fxcor and iraf_rvreidlines both
    # have cases.py and inputs.py, and a plain import gets whichever came first
    spec = importlib.util.spec_from_file_location(f"rvreid_{stem}", HERE / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CASES = _load("cases").CASES
write = _load("inputs").write

GOLD = json.loads((HERE / "rvreidlines.json").read_text(encoding="utf-8"))
NOW = re.compile(r"^(# )?\w{3} \d\d:\d\d:\d\d \d\d-\w{3}-\d{4}$", re.M)
SYSID = re.compile(r"^RVREIDLINES: .*$", re.M)


def _mask(text):
    if text is None:
        return None
    return SYSID.sub("RVREIDLINES:", NOW.sub("<now>", text))


@functools.cache
def _inputs(where: str) -> Path:
    path = Path(where) / "inputs"
    write(path)
    return path


def _bool(v):
    return v in ("yes", True)


@pytest.mark.parametrize("case", list(CASES))
def test_rvreidlines_is_iraf_s(case, tmp_path_factory):
    base = _inputs(str(tmp_path_factory.getbasetemp() / "rvreid"))
    work = tmp_path_factory.mktemp(case)
    shutil.rmtree(work)
    shutil.copytree(base, work)
    ref, imgs, params = CASES[case]
    p = {"logfiles": "rvreid.log", **params}
    kw = {}
    for k, v in p.items():
        if k in ("verbose", "trace", "override", "newaps", "addfeatures"):
            kw[k] = _bool(v)
        elif k == "logfiles":
            kw[k] = [v]
        else:
            kw[k] = v
    here = os.getcwd()
    os.chdir(work)
    try:
        r = get_task("rvreidlines").run(dict(reference=ref,
                                             images=[i for i in imgs.split(",") if i],
                                             **kw))
        gold = GOLD[case]
        out = "\n".join(r.stdout) + ("\n" if r.stdout else "")
        assert _mask(out) == _mask(gold["out.txt"] or "")
        for name in ("rvreid.log", "second.log"):
            f = Path(name)
            got = f.read_text(encoding="utf-8") if f.exists() else None
            assert _mask(got) == _mask(gold[name]), name
        dbs = {f.name: f.read_text(encoding="utf-8")
               for f in sorted(Path("database").glob("id*"))}
        assert sorted(dbs) == sorted(gold["database"])
        for name, text in dbs.items():
            assert _mask(text) == _mask(gold["database"][name]), name
        said = [w.message for w in r.warnings]
        err = gold["err.txt"] or ""
        iraf_said = [ln.removeprefix("Warning: ") for ln in err.splitlines()
                     if ln.strip()]
        assert said == iraf_said
    finally:
        os.chdir(here)
