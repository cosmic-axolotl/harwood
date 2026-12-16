"""wcsctran against IRAF 2.18 through PyRAF: tests/data/iraf_wcsctran, TAN,
linear, CDELT, rotated-LTM, 1-D and 3-D images, sections that step, flip and
drop axes, the tv system, units, formats from the parameter and from the WCS,
and lines with comments, tabs, missing fields and bad values; iraf/ what IRAF
wrote (.out) and printed on the standard error (.err).
"""

import importlib.util
import shutil
from pathlib import Path

import pytest

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_wcsctran"
_spec = importlib.util.spec_from_file_location("wcsctran_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)


@pytest.mark.parametrize("tag", list(_cases.CASES))
def test_wcsctran_is_iraf_s(tag, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for f in REF.glob("*.fits"):
        shutil.copy(f, f.name)
    for f in REF.glob("*.txt"):
        shutil.copy(f, f.name)
    Path("iraf").mkdir()
    image, inp, kw = _cases.CASES[tag]
    parts = image.split(",") if "[" not in image else [image]
    images = [p + ".fits" if "[" not in p else p.replace("[", ".fits[", 1) for p in parts]
    kw = {k: (v == "yes") if v in ("yes", "no") else v for k, v in kw.items()}
    out = f"iraf/{tag}.out"
    r = get_task("wcsctran").run(dict(input=[inp], output=[out], image=[",".join(images)],
                                      **kw))
    assert Path(out).read_text() == (REF / "iraf" / f"{tag}.out").read_text()
    err = "".join(w.message + "\n" for w in r.warnings)
    assert err == (REF / "iraf" / f"{tag}.err").read_text()
