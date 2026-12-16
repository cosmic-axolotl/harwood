"""skyctran against IRAF 2.18 through PyRAF: tests/data/iraf_skyctran, every sky
system both ways (fk4, fk4noe, fk5, icrs, apparent, ecliptic, galactic,
supergalactic), units and formats, proper motions with parallax and radial
velocity, images in their logical, physical, tv and world systems (with
sections, a cube's plane, an FK4 image with swapped axes, a galactic one, an
image without a celestial WCS), systems that do not decode, and grids; iraf/
what IRAF wrote (.out), printed (.stdout) and put on the standard error (.err).
"""

import importlib.util
import shutil
from pathlib import Path

import pytest

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_skyctran"
_spec = importlib.util.spec_from_file_location("skyctran_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)


@pytest.mark.parametrize("tag", list(_cases.CASES))
def test_skyctran_is_iraf_s(tag, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for f in list(REF.glob("*.fits")) + list(REF.glob("*.txt")):
        shutil.copy(f, f.name)
    Path("iraf").mkdir()
    inp, insys, outsys, kw = _cases.CASES[tag]
    kw = {k: (v == "yes") if v in ("yes", "no") else v for k, v in kw.items()}
    out = kw.pop("output", f"iraf/{tag}.out")
    r = get_task("skyctran").run(dict(input=[inp], output=[out], insystem=insys,
                                      outsystem=outsys, **kw))
    if out != "STDOUT":
        assert Path(out).read_text() == (REF / "iraf" / f"{tag}.out").read_text()
    printed = "".join(s + "\n" for s in (r.stdout or []))
    assert printed == (REF / "iraf" / f"{tag}.stdout").read_text()
    err = "".join(w.message + "\n" for w in r.warnings)
    assert err == (REF / "iraf" / f"{tag}.err").read_text()
