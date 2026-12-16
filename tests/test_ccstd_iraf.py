"""ccstd against IRAF 2.18 through PyRAF: tests/data/iraf_ccstd, pixel and
sky positions taken to standard coordinates and back (cartesian and polar)
through the solutions IRAF's ccmap wrote (tan, sin, car, lin, tnx with three
kinds of distortion, linear and geometric) and a solution given by hand;
iraf/ holds IRAF's output files and its complaints (.err)."""

import importlib.util
import shutil
from pathlib import Path

import pytest

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_ccstd"
_spec = importlib.util.spec_from_file_location("ccstd_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)


@pytest.mark.parametrize("tag", list(_cases.CASES))
def test_ccstd_is_iraf_s(tag, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for f in REF.iterdir():
        if f.is_file():
            shutil.copy(f, f.name)
    Path("iraf").mkdir()
    inputs, kw = _cases.CASES[tag]
    kw = {k: (v == "yes") if v in ("yes", "no") else v for k, v in kw.items()}
    outs = kw.pop("output", f"iraf/{tag}.out").split(",")
    if "solutions" in kw:
        kw["solutions"] = kw["solutions"].split(",")
    r = get_task("ccstd").run(dict(input=inputs, output=outs, **kw))
    for out in outs:
        assert Path(out).read_text() == (REF / out).read_text(), out
    told = [w.message for w in r.warnings]
    said = (REF / "iraf" / f"{tag}.err").read_text().splitlines()
    assert [t for t in told if t] == said
