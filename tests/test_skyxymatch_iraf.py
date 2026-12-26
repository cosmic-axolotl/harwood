"""skyxymatch, skymap and sregister (core.skywcs + core.slalib) against IRAF.

tests/data/iraf_skyxymatch: a FK5 J2000 TAN reference and inputs in FK4 (with
and without E-terms, by EQUINOX, EPOCH or RADECSYS), ICRS, FK5 J1990, apparent
place (DATE-OBS), ecliptic (MJD-OBS), galactic and supergalactic, SIN and ARC,
swapped axes, no WCS, and systems that cannot be decoded (mk.py); iraf/ holds
IRAF 2.18's files and messages (runiraf.py). Every line must be IRAF's.

tests/data/iraf_sregister: skymap's databases and results, sregister's images.
"""

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core.registry import get_task

DATA = Path(__file__).parent / "data"
SX = DATA / "iraf_skyxymatch"
SR = DATA / "iraf_sregister"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_sx = _load(SX / "cases.py", "skyxymatch_cases")
_sr = _load(SR / "cases.py", "sregister_cases")
KERNEL = {"DATE", "IRAF-TLM", "ORIGIN", "EXTEND", "SIMPLE", "BITPIX", "NAXIS", "NAXIS1",
          "NAXIS2", ""}


def _copy(src, dest):
    for f in src.iterdir():
        if f.suffix in (".fits", ".txt"):
            shutil.copy(f, dest / f.name)


@pytest.fixture
def sx(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _copy(SX, tmp_path)
    (tmp_path / "iraf").mkdir()
    return tmp_path


@pytest.fixture
def sr(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _copy(SR, tmp_path)
    (tmp_path / "iraf").mkdir()
    return tmp_path


def _text(path):
    return Path(path).read_text().splitlines()


ALL = {**_sx.CASES, **{k: (*v, True) for k, v in _sx.ONEOUT.items()}}


@pytest.mark.parametrize("tag", list(ALL))
def test_skyxymatch_is_iraf_s(tag, sx):
    ins, refs, kw = ALL[tag][:3]
    one = len(ALL[tag]) > 3 or len(ins) == 1
    outs = [f"iraf/{tag}.txt"] if one else [f"iraf/{tag}_{i}.txt" for i in range(len(ins))]
    r = get_task("skyxymatch").run(dict(input=[i + ".fits" for i in ins],
                                        reference=[x + ".fits" for x in refs],
                                        output=outs, **kw))
    for o in outs:
        assert _text(o) == _text(SX / o)
    assert (r.stdout[0] if r.stdout else "").splitlines() == \
        (SX / "iraf" / f"{tag}.out").read_text().rstrip("\n").splitlines()


def test_skyxymatch_to_the_standard_output(sx):
    r = get_task("skyxymatch").run(dict(input=["ifk4.fits"], reference=["rfk5.fits"],
                                        nx=2, ny=2))
    assert r.stdout[0].splitlines() == \
        (SX / "iraf" / "s_stdout.out").read_text().rstrip("\n").splitlines()


@pytest.mark.parametrize("tag", list(_sr.MAP))
def test_skymap_is_iraf_s(tag, sr):
    ins, refs, db, kw = _sr.MAP[tag]
    kw = {k: v for k, v in kw.items() if k != "interactive"}
    if "results" in kw:
        kw["results"] = [kw["results"]]
    if "transforms" in kw:
        kw["transforms"] = [kw["transforms"]]
    r = get_task("skymap").run(dict(input=[i + ".fits" for i in ins],
                                    reference=[x + ".fits" for x in refs], database=db, **kw))

    def body(path):
        return [line for line in _text(path) if not line.startswith("#")]

    assert body(db) == body(SR / "iraf" / db)
    if "results" in kw:
        assert Path(kw["results"][0]).read_text() == (SR / "iraf" / kw["results"][0]).read_text()
    assert not Path("imxymatch.1").exists()
    assert [x for x in r.stdout[0].splitlines() if x] == \
        [x for x in _text(SR / "iraf" / f"{tag}.out") if x]


@pytest.mark.parametrize("tag", list(_sr.REG))
def test_sregister_is_iraf_s(tag, sr):
    ins, refs, kw = _sr.REG[tag]
    outs = [f"iraf/{tag}_{i}.fits" for i in range(len(ins))]
    r = get_task("sregister").run(dict(input=[i + ".fits" for i in ins],
                                       reference=[x + ".fits" for x in refs],
                                       output=",".join(outs), **kw))
    for o in outs:
        ours, iraf = fits.open(o)[0], fits.open(SR / o)[0]
        assert ours.data.dtype == iraf.data.dtype
        assert np.array_equal(ours.data, iraf.data)
        cards = [c.image for c in ours.header.cards]
        for card in iraf.header.cards:
            if card.keyword not in KERNEL:
                assert card.image in cards
    assert not Path("sregister.db").exists()
    assert [x for x in "\n".join(r.stdout).replace("\\", "/").splitlines() if x] == \
        [x for x in _text(SR / "iraf" / f"{tag}.out") if x]
