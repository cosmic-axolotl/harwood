"""wcsreset and wcsedit (core.wcsedit on core.imwcs) against IRAF 2.18.

tests/data/iraf_wcsedit: the images of iraf_wcscopy (TAN with CD, CDELT with
LTV, SIN with CROTA2 and LTM, linear, WAVE, GLON-CAR, none, a long label) and
a multispec, a 1-D equispec and one with a rotated LTM (mk.py); cases.py the
calls -- every wcsreset system, wcsedit on each parameter, axes lists good and
bad, abbreviations, other systems, a new image, and the command mode. iraf/
holds what IRAF made of each image and what it printed (runiraf.py). Every
card is compared as text, but those the FITS kernel writes itself.
"""

import importlib.util
import shutil
from pathlib import Path

import pytest
from astropy.io import fits

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_wcsedit"
_spec = importlib.util.spec_from_file_location("wcsedit_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)
SKIP = {"DATE", "IRAF-TLM", "ORIGIN", "EXTEND", "SIMPLE", "BITPIX", "NAXIS", "NAXIS1",
        "NAXIS2", ""}


def _cards(path):
    return [c.image for c in fits.getheader(path).cards if c.keyword not in SKIP]


def _text(r):
    return "".join(s + "\n" for s in (r.stdout or []))


def _check(tag, r):
    assert _text(r) == (REF / "iraf" / f"{tag}.out").read_text()
    err = "".join(w.message + "\n" for w in r.warnings)
    assert err == (REF / "iraf" / f"{tag}.err").read_text()
    assert _cards(f"iraf/{tag}.fits") == _cards(REF / "iraf" / f"{tag}.fits")


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("iraf").mkdir()
    return tmp_path


@pytest.mark.parametrize("tag", list(_cases.RESET))
def test_wcsreset_is_iraf_s(tag, work):
    image, wcs = _cases.RESET[tag]
    shutil.copy(REF / f"{image}.fits", f"iraf/{tag}.fits")
    r = get_task("wcsreset").run(dict(image=[f"iraf/{tag}.fits"], wcs=wcs))
    _check(tag, r)


#: IRAF leaves `install` unset when the system is not found and, with what
#: the stack held, writes the new empty system over the image's WCS.
UNSET = {"e_phys_abbr"}


@pytest.mark.parametrize("tag", sorted(set(_cases.EDIT) - UNSET))
def test_wcsedit_is_iraf_s(tag, work):
    image, par, value, a1, a2, kw = _cases.EDIT[tag]
    shutil.copy(REF / f"{image}.fits", f"iraf/{tag}.fits")
    kw = {k: (v == "yes") if v in ("yes", "no") else v for k, v in kw.items()}
    r = get_task("wcsedit").run(dict(image=[f"iraf/{tag}.fits"], parameter=par,
                                     value=value, axes1=a1, axes2=a2, **kw))
    _check(tag, r)


@pytest.mark.parametrize("tag", list(_cases.CMDS))
def test_wcsedit_commands_are_iraf_s(tag, work):
    image, cmds = _cases.CMDS[tag]
    shutil.copy(REF / f"{image}.fits", f"iraf/{tag}.fits")
    Path("c.txt").write_text(cmds)
    r = get_task("wcsedit").run(dict(image=[f"iraf/{tag}.fits"], parameter="", value="",
                                     interactive=True, commands="c.txt"))
    _check(tag, r)


def test_a_system_not_found_leaves_the_image_alone(work):
    """IRAF prints the message and then, its flag unset, may write the empty
    new system over the WCS; harwood leaves the image as it was."""
    shutil.copy(REF / "rtan.fits", "iraf/e_phys_abbr.fits")
    r = get_task("wcsedit").run(dict(image=["iraf/e_phys_abbr.fits"], parameter="crval",
                                     value="5", axes1="1", wcs="phys"))
    assert _text(r) == (REF / "iraf" / "e_phys_abbr.out").read_text()
    assert _cards("iraf/e_phys_abbr.fits") == _cards(REF / "rtan.fits")


def test_wcsedit_creates_a_new_image(work):
    r = get_task("wcsedit").run(dict(image=["iraf/e_new.fits"], parameter="crval",
                                     value="10", axes1="1", wcsdim=2))
    _check("e_new", r)
