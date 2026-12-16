"""mkcwcs and mkcwwcs against IRAF 2.18's own CL (these are CL scripts, which
PyRAF would translate): tests/data/iraf_mkcwcs, a plain image, a cube, TAN
and CDELT images, new headers, a reference WCS; iraf/ what irafcl made of
each (runiraf.py writes and runs iraf/run.cl). Every card is compared as
text, but those the FITS kernel writes itself.
"""

import importlib.util
import shutil
from pathlib import Path

import pytest
from astropy.io import fits

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_mkcwcs"
_spec = importlib.util.spec_from_file_location("mkcwcs_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)
SKIP = {"DATE", "IRAF-TLM", "ORIGIN", "EXTEND", "SIMPLE", "BITPIX", "NAXIS", "NAXIS1",
        "NAXIS2", "NAXIS3", ""}


def _cards(path):
    return [c.image for c in fits.getheader(path).cards if c.keyword not in SKIP]


@pytest.mark.parametrize("tag", list(_cases.CASES))
def test_mkcwcs_is_iraf_s(tag, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    task, image, ref, kw = _cases.CASES[tag]
    Path("iraf").mkdir()
    out = f"iraf/{tag}.fits"
    if image:
        shutil.copy(REF / f"{image}.fits", out)
    if ref:
        shutil.copy(REF / f"{ref}.fits", f"{ref}.fits")
    kw = {k: (None if v == "INDEF" else (v == "yes") if v in ("yes", "no") else v)
          for k, v in kw.items()}
    get_task(task).run(dict(wcsname=out, wcsref=f"{ref}.fits" if ref else "", **kw))
    assert _cards(out) == _cards(REF / "iraf" / f"{tag}.fits")
