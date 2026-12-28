"""imcctran against IRAF 2.18 through PyRAF: tests/data/iraf_imcctran, TAN,
SIN (CDELT and CROTA2), CAR (longpole) images in FK5, FK4 (with swapped axes)
and galactic, a cube, an image without a celestial WCS, to every sky system,
updating and only showing; iraf/ what IRAF printed (.out) and the headers it
left (.fits), compared card by card as text.
"""

import importlib.util
import shutil
from pathlib import Path

import pytest
from astropy.io import fits

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_imcctran"
_spec = importlib.util.spec_from_file_location("imcctran_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)
_near = importlib.util.spec_from_file_location("near", Path(__file__).parent / "near.py")
near = importlib.util.module_from_spec(_near)
_near.loader.exec_module(near)
SKIP = {"DATE", "IRAF-TLM", "ORIGIN", "EXTEND", "SIMPLE", "BITPIX", "NAXIS", "NAXIS1",
        "NAXIS2", "NAXIS3", ""}
#: IRAF transforms a cube's two celestial axes through mw_c1tran, which reads
#: the second coordinate from memory never set (its Ymag comes out 4527);
#: harwood transforms both.
DEVIATES = {"cube_gal"}


def _cards(path):
    return [c.image for c in fits.getheader(path).cards if c.keyword not in SKIP]


@pytest.mark.parametrize("tag", [t for t in _cases.CASES if t not in DEVIATES])
def test_imcctran_is_iraf_s(tag, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for f in REF.glob("*.fits"):
        shutil.copy(f, f.name)
    Path("iraf").mkdir()
    image, outsys, kw = _cases.CASES[tag]
    kw = {k: (v == "yes") if v in ("yes", "no") else v for k, v in kw.items()}
    out = f"iraf/{tag}.fits"
    shutil.copy(f"{image}.fits", out)
    r = get_task("imcctran").run(dict(image=[out], outsystem=outsys, **kw))
    printed = "".join(s + "\n" for s in (r.stdout or [])).replace("\\", "/")
    near.same(printed, (REF / "iraf" / f"{tag}.out").read_text())
    near.same(_cards(out), _cards(REF / "iraf" / f"{tag}.fits"))


def test_a_cube_is_converted_as_its_plane(tmp_path, monkeypatch):
    """The cube's celestial plane gets the rotation the 2-D image gets."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(REF / "cube.fits", "cube.fits")
    r = get_task("imcctran").run(dict(image=["cube.fits"], outsystem="galactic"))
    text = "\n".join(r.stdout)
    assert "Crval1,2: 83:36:00.0, 22:00:36.0 -> 184:32:41.2, -5:48:45.6" in text
    line = next(s for s in r.stdout if "Rms" in s)
    xrms = float(line.split("X fit:")[1].split()[0])
    yrms = float(line.split("Y fit:")[1].split()[0])
    assert xrms < 1e-6 and yrms < 1e-6
