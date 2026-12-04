"""wcscopy, and core.imwcs (IRAF's mw_loadim/mw_saveim), against IRAF.

tests/data/iraf_wcscopy: the reference and target images make.py writes --
TAN with a CD matrix, CDELT with EPOCH, LTV and LTM, CDELT with CROTA2, a
linear axis with a label, WAT strings over two cards, GLON/GLAT, no WCS at all,
and targets with their own WCS, PC cards, junk WAT cards, a WAXMAP and HISTORY
-- and in iraf/ what IRAF 2.18's wcscopy made of each pair (runiraf.py), with
what it printed. Every card is compared as text, but those the FITS kernel
writes itself (SIMPLE, BITPIX, NAXISn, EXTEND, ORIGIN and the dates).
"""

import importlib.util
import shutil
from pathlib import Path

import pytest
from astropy.io import fits

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_wcscopy"
_spec = importlib.util.spec_from_file_location("wcscopy_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)
CASES = dict(_cases.CASES, c_new=(None, "rtan"))
SKIP = {"DATE", "IRAF-TLM", "ORIGIN", "EXTEND", "SIMPLE", "BITPIX", "NAXIS", "NAXIS1",
        "NAXIS2", ""}


def _cards(path):
    return [c.image for c in fits.getheader(path).cards if c.keyword not in SKIP]


@pytest.mark.parametrize("tag", list(CASES))
def test_wcscopy_is_iraf_s(tag, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target, reference = CASES[tag]
    Path("iraf").mkdir()
    out = f"iraf/{tag}.fits"
    if target:
        shutil.copy(REF / f"{target}.fits", out)
    shutil.copy(REF / f"{reference}.fits", f"{reference}.fits")
    r = get_task("wcscopy").run(dict(images=[out], refimages=[f"{reference}.fits"]))
    assert _cards(out) == _cards(REF / "iraf" / f"{tag}.fits")
    if tag == "c_new":
        assert fits.getheader(out)["BITPIX"] == -32 and fits.getheader(out)["NAXIS"] == 0
    assert r.stdout[0] == (REF / "iraf" / f"{tag}.out").read_text().rstrip("\n")


def test_one_reference_for_many(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("ttan", "tplain", "rtan"):
        shutil.copy(REF / f"{name}.fits", f"{name}.fits")
    r = get_task("wcscopy").run(dict(images=["ttan.fits", "tplain.fits"],
                                     refimages=["rtan.fits"], verbose=False))
    assert not r.stdout
    assert _cards("ttan.fits") == _cards(REF / "iraf" / "c_tan_tan.fits")
