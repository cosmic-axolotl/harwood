"""ccfind against IRAF 2.18 through PyRAF: tests/data/iraf_ccfind, a
catalogue's stars located in a frame through its WCS (centred or not, other
boxes, background and data limits, in degrees, galactic, B1950, other
columns and formats) and through a reference point, scale and rotation
(given, from header keywords, out of range, with sin); iraf/ holds IRAF's
output files (.out), what it printed (.txt) and complained of (.err)."""

import importlib.util
import shutil
from pathlib import Path

import pytest

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_ccfind"
_spec = importlib.util.spec_from_file_location("ccfind_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)


@pytest.mark.parametrize("tag", list(_cases.CASES))
def test_ccfind_is_iraf_s(tag, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for f in REF.iterdir():
        if f.is_file():
            shutil.copy(f, f.name)
    Path("iraf").mkdir()
    ins, imgs, kw = _cases.CASES[tag]
    kw = {k: (v == "yes") if v in ("yes", "no") else v for k, v in kw.items()}
    outs = ([f"iraf/{tag}.out"] if len(ins) == 1
            else [f"iraf/{tag}_{i}.out" for i in range(len(ins))])
    r = get_task("ccfind").run(dict(input=ins, output=outs,
                                    images=[i + ".fits" for i in imgs], **kw))
    printed = "".join(s + "\n" for s in (r.stdout or []))
    assert printed == (REF / "iraf" / f"{tag}.txt").read_text()
    for out in outs:
        assert Path(out).read_text() == (REF / out).read_text(), out
    told = [w.message for w in r.warnings]
    assert told == (REF / "iraf" / f"{tag}.err").read_text().splitlines()
