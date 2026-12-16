"""ccxymatch against IRAF 2.18 through PyRAF: tests/data/iraf_ccxymatch, a
pixel list matched to a catalogue of ra / dec by triangles (more and fewer
stars than nmatch, other tolerances, ratio, separation), by tolerance after a
given scale and rotation, from tie points, in degrees, with sin, in other
columns and formats, with lists too short or empty, several inputs to one
reference and pair by pair; iraf/ holds the output files IRAF wrote (.out)
and what it printed (.txt)."""

import importlib.util
import shutil
from pathlib import Path

import pytest

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_ccxymatch"
_spec = importlib.util.spec_from_file_location("ccxymatch_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)


@pytest.mark.parametrize("tag", list(_cases.CASES))
def test_ccxymatch_is_iraf_s(tag, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for f in REF.iterdir():
        if f.is_file():
            shutil.copy(f, f.name)
    Path("iraf").mkdir()
    ins, refs, kw = _cases.CASES[tag]
    kw = {k: (v == "yes") if v in ("yes", "no") else v for k, v in kw.items()}
    outs = ([f"iraf/{tag}.out"] if len(ins) == 1
            else [f"iraf/{tag}_{i}.out" for i in range(len(ins))])
    r = get_task("ccxymatch").run(dict(input=ins, reference=refs, output=outs, **kw))
    printed = "".join(s + "\n" for s in (r.stdout or []))
    assert printed == (REF / "iraf" / f"{tag}.txt").read_text()
    for out in outs:
        assert Path(out).read_text() == (REF / out).read_text(), out
