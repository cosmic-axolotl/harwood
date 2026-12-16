"""ccsetwcs against IRAF 2.18 through PyRAF: tests/data/iraf_ccsetwcs, the
solutions IRAF's ccmap wrote (tan, sin, car, lin, tnx with three kinds of
distortion, in hours, degrees, radians, galactic and B1950, transposed, on
images with a physical system) and WCSs given by hand; iraf/ holds what IRAF
printed (.out), complained of (.err) and the headers it wrote (.fits)."""

import importlib.util
import shutil
from pathlib import Path

import pytest
from astropy.io import fits

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_ccsetwcs"
_spec = importlib.util.spec_from_file_location("ccsetwcs_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)
SKIP = {"DATE", "IRAF-TLM", "ORIGIN", "EXTEND", "SIMPLE", "BITPIX", "NAXIS", "NAXIS1",
        "NAXIS2", "NAXIS3", ""}


def _cards(path):
    return [c.image for c in fits.getheader(path).cards if c.keyword not in SKIP]


@pytest.mark.parametrize("tag", list(_cases.CASES))
def test_ccsetwcs_is_iraf_s(tag, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for f in REF.iterdir():
        if f.is_file():
            shutil.copy(f, f.name)
    Path("iraf").mkdir()
    imgs, kw = _cases.CASES[tag]
    kw = {k: (v == "yes") if v in ("yes", "no") else v for k, v in kw.items()}
    if "solutions" in kw:
        kw["solutions"] = kw["solutions"].split(",")
    names = []
    for i, im in enumerate(imgs):
        out = f"iraf/{tag}.fits" if len(imgs) == 1 else f"iraf/{tag}_{i}.fits"
        shutil.copy(f"{im}.fits", out)
        names.append(out)
    err = (REF / "iraf" / f"{tag}.err").read_text()
    if err:
        with pytest.raises(Exception, match=err.strip()):
            get_task("ccsetwcs").run(dict(images=names, **kw))
        return
    r = get_task("ccsetwcs").run(dict(images=names, **kw))
    printed = "".join(s + "\n" for s in (r.stdout or []))
    assert printed == (REF / "iraf" / f"{tag}.out").read_text()
    for name in names:
        assert _cards(name) == _cards(REF / name), name
