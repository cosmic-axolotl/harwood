"""cctran against IRAF 2.18 through PyRAF: tests/data/iraf_cctran, the
solutions IRAF's ccmap wrote for tests/data/iraf_ccmap (tan, sin, arc, car,
lin, tnx with polynomial, chebyshev and legendre distortion, in hours,
degrees, radians, galactic and B1950, every geometry) applied forwards and
backwards, a WCS given by hand without a database, formats, columns, a
missing record and lines it cannot read; iraf/ holds IRAF's output files and
its complaints (.err)."""

import importlib.util
import shutil
from pathlib import Path

import pytest

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_cctran"
_spec = importlib.util.spec_from_file_location("cctran_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)


@pytest.mark.parametrize("tag", list(_cases.CASES))
def test_cctran_is_iraf_s(tag, tmp_path, monkeypatch):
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
    r = get_task("cctran").run(dict(input=inputs, output=outs, **kw))
    for out in outs:
        assert Path(out).read_text() == (REF / out).read_text(), out
    told = [w.message for w in r.warnings]
    said = (REF / "iraf" / f"{tag}.err").read_text().splitlines()
    assert [t for t in told if t] == said
