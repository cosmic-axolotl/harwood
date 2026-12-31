"""wcsmap and wregister (and so wcsxymatch -> geomap -> geotran -> wcscopy, with
geotran's WCS written by core.imwcs.saveim) against IRAF.

tests/data/iraf_wregister: a reference image with a TAN WCS and two inputs --
one rotated by ten degrees, one SIN with an LTV -- each with the same five
stars; iraf/ holds IRAF 2.18's wcsmap databases, results file and messages, and
wregister's images (runiraf.py, interactive=no). Pixels must be equal, and every
header card IRAF wrote must be there as IRAF wrote it.
"""

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core.registry import get_task

REF = Path(__file__).parent / "data" / "iraf_wregister"
_spec = importlib.util.spec_from_file_location("wregister_cases", REF / "cases.py")
_cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cases)
KERNEL = {"DATE", "IRAF-TLM", "ORIGIN", "EXTEND", "SIMPLE", "BITPIX", "NAXIS", "NAXIS1",
          "NAXIS2", ""}


@pytest.fixture
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("ref.fits", "in1.fits", "in2.fits"):
        shutil.copy(REF / name, name)
    return tmp_path


def _lines(text):
    return [line for line in text.splitlines() if line]


@pytest.mark.parametrize("tag", list(_cases.MAP))
def test_wcsmap_is_iraf_s(tag, here):
    ins, refs, db, kw = _cases.MAP[tag]
    kw = {k: v for k, v in kw.items() if k != "interactive"}
    if "results" in kw:
        kw["results"] = [kw["results"]]
    if "transforms" in kw:
        kw["transforms"] = [kw["transforms"]]
    r = get_task("wcsmap").run(dict(input=[i + ".fits" for i in ins],
                                    reference=[x + ".fits" for x in refs], database=db, **kw))

    def body(path):
        return [line for line in Path(path).read_text().splitlines()
                if not line.startswith("#")]

    assert body(db) == body(REF / "iraf" / db)
    if "results" in kw:
        assert Path(kw["results"][0]).read_text() == (REF / "iraf" / kw["results"][0]).read_text()
    assert not Path("imxymatch.1").exists()
    assert _lines(r.stdout[0]) == _lines((REF / "iraf" / f"{tag}.out").read_text())


@pytest.mark.parametrize("tag", list(_cases.REG))
def test_wregister_is_iraf_s(tag, here):
    ins, refs, kw = _cases.REG[tag]
    Path("iraf").mkdir()
    outs = [f"iraf/{tag}_{i}.fits" for i in range(len(ins))]
    r = get_task("wregister").run(dict(input=[i + ".fits" for i in ins],
                                       reference=[x + ".fits" for x in refs],
                                       output=",".join(outs), **kw))
    for o in outs:
        ours, iraf = fits.open(o)[0], fits.open(REF / o)[0]
        assert ours.data.dtype == iraf.data.dtype
        assert np.array_equal(ours.data, iraf.data)
        cards = [c.image for c in ours.header.cards]
        for card in iraf.header.cards:
            if card.keyword not in KERNEL:
                assert card.image in cards
    assert not Path("wregister.db").exists()
    assert _lines("\n".join(r.stdout).replace("\\", "/")) == \
        _lines((REF / "iraf" / f"{tag}.out").read_text())


def test_two_at_once_in_a_folder_do_not_share_their_files(here):
    """Four wregister at once on M92 gave one the transformation of another, in silence."""
    from concurrent.futures import ThreadPoolExecutor

    from harwood.tasks import immatch

    with ThreadPoolExecutor(8) as pool:
        names = list(pool.map(lambda _: immatch._claimed("wregister.db", "tmpdb"), range(8)))
    assert names.count("wregister.db") == 1
    Path("imxymatch.1").write_text("another's")
    Path("wregister.db").write_text("another's")
    r = get_task("wregister").run(dict(input=["in1.fits"], reference=["ref.fits"],
                                       output="moved.fits"))
    assert "wregister.db" not in r.stdout[-1]
    for name in ("imxymatch.1", "wregister.db"):
        assert Path(name).read_text() == "another's"
