"""geotran against IRAF's own output.

tests/data/iraf_geotran holds a small synthetic frame (img.fits, its short copy
simg.fits and wimg.fits with a celestial WCS; make.py made them), the geomap
databases IRAF 2.18 fitted to two coordinate lists (a rotated and scaled field,
and the same with a quadratic distortion), and what IRAF's geotran printed and
wrote for every case in cases.py: each interpolant (sinc and lsinc with their
widths, look-up tables and fixed shift, drizzle with a full and a partial pixel
fraction), the output geometry, blocks, sampled surfaces, boundaries, flux
conservation, the parameters that override the record, and no database at all.
runiraf.py is the PyRAF script. The messages must be IRAF's line for line; the
images' pixels must have IRAF's SHA-256 (images.json), and their LTM, LTV,
CRPIX and CD IRAF's values to 1e-12.
"""

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pytest
from astropy.io import fits

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_geotran"
_spec = importlib.util.spec_from_file_location("geotran_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)
MAPS, CASES = _cases.MAPS, _cases.CASES
IMAGES = json.loads((REF / "images.json").read_text())


def _value(v):
    if v == "INDEF":
        return None
    if v in ("yes", "no"):
        return v == "yes"
    return v


@pytest.mark.parametrize("tag", list(CASES))
def test_geotran_is_iraf_s(tag, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("img.fits", "simg.fits", "wimg.fits"):
        shutil.copy(REF / name, name)
    Path("iraf").mkdir()
    for t in MAPS:
        shutil.copy(REF / f"{t}.db", f"iraf/{t}.db")
    image, db, kw = CASES[tag]
    record = MAPS[db][0] if db else ""
    r = get_task("geotran").run(dict(
        input=[f"{image}.fits"], output=f"iraf/{tag}.fits",
        database=f"iraf/{db}.db" if db else "", transforms=[record] if record else [],
        **{k: _value(v) for k, v in kw.items()}))
    assert "\n".join(r.stdout).replace("\\", "/") + "\n" == (REF / f"{tag}.out").read_text()
    ref = IMAGES[f"{tag}.fits"]
    d = fits.getdata(f"iraf/{tag}.fits")
    h = fits.getheader(f"iraf/{tag}.fits")
    assert d.dtype.str == ref["dtype"] and list(d.shape) == ref["shape"]
    big = d.astype(d.dtype.newbyteorder(">"))
    assert hashlib.sha256(big.tobytes()).hexdigest() == ref["sha256"], "pixels"
    for key, value in ref["wcs"].items():
        assert h[key] == pytest.approx(value, rel=1e-12, abs=1e-12), key


def test_the_last_record_of_a_name_is_the_one_used(tmp_path, monkeypatch):
    """dtmap keeps one offset per name, the last one's."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(REF / "img.fits", "img.fits")
    text = (REF / "lin.db").read_text()
    Path("two.db").write_text((REF / "rot.db").read_text().replace("lin.xy", "lin.xy")
                              + text)
    get_task("geotran").run(dict(input=["img.fits"], output="a.fits", database="two.db",
                                 transforms=["lin.xy"], verbose=False))
    big = fits.getdata("a.fits")
    big = big.astype(big.dtype.newbyteorder(">"))
    assert hashlib.sha256(big.tobytes()).hexdigest() == IMAGES["t_def.fits"]["sha256"]
