"""starfind against IRAF 2.18 through PyRAF: tests/data/iraf_starfind (mk.py
makes the frame, cases.py the cases, runiraf.py the reference in iraf/).
Each case's star list is compared whole -- header, every star's columns,
the world columns in the image's three systems and given formats -- and so is
what verbose prints; also the default name, image.obj.N with N the next
version."""

import importlib.util
import os
import shutil
from pathlib import Path

import pytest

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_starfind"
_spec = importlib.util.spec_from_file_location("starfind_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)


@pytest.fixture
def here(tmp_path):
    for f in ("im.fits", "strip.fits"):
        shutil.copy(REF / f, tmp_path / f)
    (tmp_path / "iraf").mkdir()
    old = os.getcwd()
    os.chdir(tmp_path)
    yield tmp_path
    os.chdir(old)


@pytest.mark.parametrize("tag", list(_cases.CASES))
def test_starfind_is_iraf_s(here, tag):
    img, kw = _cases.CASES[tag]
    r = get_task("starfind").run(dict(image=[img + ".fits"], output=[f"iraf/{tag}.out"],
                                      **kw))
    assert Path(f"iraf/{tag}.out").read_text() == (REF / "iraf" / f"{tag}.out").read_text()
    said = (REF / "iraf" / f"{tag}.txt").read_text()
    assert "\n".join(r.stdout) + ("\n" if r.stdout else "") == said


def test_starfind_default_name(here):
    for _ in range(2):
        get_task("starfind").run(dict(image=["im.fits"], output=["default"], hwhmpsf=1.5,
                                      threshold=60.0))
    got = sorted(str(p) for p in here.glob("im.fits.obj.*"))
    assert [Path(g).name for g in got] == \
        (REF / "iraf" / "defname.txt").read_text().split()
