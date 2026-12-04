"""wcsxymatch, and core.mwctran (mw_sctran with the TAN, SIN and ARC drivers),
against IRAF.

tests/data/iraf_wcsxymatch: reference and input images with TAN, SIN (CDELT,
CROTA2, LTV and a half-scale LTM), ARC and swapped RA/DEC axes, linear WCS with
and without a format attribute, and none at all; two coordinate lists, in hours
and in degrees. iraf/ holds what IRAF 2.18's wcsxymatch wrote for each case of
cases.py (grids clipped to the image, the warnings it writes when a WCS is
missing or the axes differ, transpose, formats, one reference for two inputs --
where IRAF prints an empty reference name for the second) and printed.
The pixels are zeros, for size: only the headers matter.
"""

import importlib.util
import shutil
from pathlib import Path

import pytest

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_wcsxymatch"
_spec = importlib.util.spec_from_file_location("wcsxymatch_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)
CASES = _cases.CASES


@pytest.fixture
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for f in REF.iterdir():
        if f.suffix in (".fits", ".txt"):
            shutil.copy(f, f.name)
    Path("iraf").mkdir()
    return tmp_path


@pytest.mark.parametrize("tag", list(CASES))
def test_wcsxymatch_is_iraf_s(tag, here):
    ins, refs, kw = CASES[tag]
    outs = ([f"iraf/{tag}.txt"] if len(ins) == 1
            else [f"iraf/{tag}_{i}.txt" for i in range(len(ins))])
    r = get_task("wcsxymatch").run(dict(input=[i + ".fits" for i in ins],
                                        reference=[x + ".fits" for x in refs],
                                        output=outs, **kw))
    for o in outs:
        assert Path(o).read_text() == (REF / o).read_text()
    printed = (REF / "iraf" / f"{tag}.out").read_text().rstrip("\n")
    assert (r.stdout[0] if r.stdout else "") == printed


def test_standard_output(here):
    r = get_task("wcsxymatch").run(dict(input=["rrot.fits"], reference=["rtan.fits"],
                                        nx=2, ny=2))
    assert r.stdout[0] == (REF / "iraf" / "x_stdout.out").read_text().rstrip("\n")


def test_one_output_for_two_inputs_is_refused(here):
    with pytest.raises(ValueError, match="output coords files"):
        get_task("wcsxymatch").run(dict(input=["rrot.fits", "rarc.fits"],
                                        reference=["rtan.fits"], output=["one.txt"]))
