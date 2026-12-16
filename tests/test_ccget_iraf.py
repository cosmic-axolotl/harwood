"""ccget against IRAF 2.18 through PyRAF: tests/data/iraf_ccget, the records
of text catalogues in a field (small, wide, across 0h, at the pole), written
whole, by columns, column ranges, names and expressions with and without
formats, with the coordinates in galactic or B1950, a field centre given in
another system or unit, several catalogues to one file and pair by pair;
iraf/ holds the files IRAF wrote (.out), what it printed (.txt) and its
complaints (.err)."""

import importlib.util
import shutil
from pathlib import Path

import pytest

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_ccget"
_spec = importlib.util.spec_from_file_location("ccget_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)


@pytest.mark.parametrize("tag", list(_cases.CASES))
def test_ccget_is_iraf_s(tag, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for f in REF.iterdir():
        if f.is_file():
            shutil.copy(f, f.name)
    Path("iraf").mkdir()
    ins, kw = _cases.CASES[tag]
    kw = {k: (v == "yes") if v in ("yes", "no") else v for k, v in kw.items()}
    out = kw.pop("output", None)
    outs = ([out] if out else [f"iraf/{tag}.out"] if len(ins) == 1
            else [f"iraf/{tag}_{i}.out" for i in range(len(ins))])
    r = get_task("ccget").run(dict(input=ins, output=outs, **kw))
    printed = "".join(s + "\n" for s in (r.stdout or []))
    assert printed == (REF / "iraf" / f"{tag}.txt").read_text()
    for o in outs:
        assert Path(o).read_text() == (REF / o).read_text(), o
    told = [w.message for w in r.warnings]
    assert told == (REF / "iraf" / f"{tag}.err").read_text().splitlines()
