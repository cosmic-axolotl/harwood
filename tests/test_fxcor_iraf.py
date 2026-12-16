"""fxcor against IRAF 2.18's (noao.rv), in batch: tests/data/iraf_fxcor holds what
IRAF printed and warned of, its <output>.txt and .log, and the headers imupdate
wrote, for each case of cases.py on the spectra inputs.py writes -- a G star
template at rest and at +100 km/s, objects at +350 and -1200 km/s (the latter
rebinned), on a log-linear grid, at z 0.23, a two-aperture multispec; the
heliocentric correction from EXPTIME, UTMIDDLE and an OBSERVAT, and missing;
every fit function, verbose mode, filter and sample, the continuum options,
rebinning, a window in km/s, pixel correlation and the errors. Character for
character, the time stamps and the system's name aside."""

from __future__ import annotations

import functools
import importlib.util
import json
import os
import re
import shutil
from pathlib import Path

import pytest
from astropy.io import fits

from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_fxcor"


def _load(stem):
    # by path, under a name of its own: iraf_fxcor and iraf_rvreidlines both
    # have cases.py and inputs.py, and a plain import gets whichever came first
    spec = importlib.util.spec_from_file_location(f"fxcor_{stem}", HERE / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CASES = _load("cases").CASES
write = _load("inputs").write

GOLD = json.loads((HERE / "fxcor.json").read_text(encoding="utf-8"))
STAMP = re.compile(r"^#K (IRAF|USER|HOST|DATE|TIME) .*\n", re.M)
SYSID = re.compile(r"(Correlation\n)\t   .*\n")
CRASH = re.compile(r'ERROR: Error running IRAF task fxcor\nIRAF task terminated '
                   r'abnormally\nERROR \(\d+, "(.*?)\x07?"\)\n\n')
NAMES = {"continpars.order": "c_order", "continpars.c_function": "c_function",
         "filtpars.f_type": "f_type", "filtpars.cuton": "f_cuton",
         "filtpars.cutoff": "f_cutoff", "filtpars.fullon": "f_fullon",
         "filtpars.fulloff": "f_fulloff"}


def _mask(text):
    return None if text is None else SYSID.sub(r"\1\t   <sysid>\n", STAMP.sub("", text))


@functools.cache
def _inputs(where: str) -> Path:
    path = Path(where) / "inputs"
    write(path)
    return path


def _params(case: str) -> dict:
    objects, templates, params = CASES[case]
    kw = {"objects": objects.split(","), "templates": templates.split(","),
          "output": "fx"}
    for k, v in params.items():
        if v in ("yes", "no"):
            v = v == "yes"
        elif v == "INDEF":
            v = None
        kw[NAMES.get(k, k)] = v
    return kw


def _run(case, tmp_path_factory):
    base = _inputs(str(tmp_path_factory.getbasetemp() / "fxcor"))
    work = tmp_path_factory.mktemp(case)
    shutil.rmtree(work)
    shutil.copytree(base, work)
    here = os.getcwd()
    os.chdir(work)
    try:
        try:
            r = get_task("fxcor").run(_params(case))
            failed = None
        except Exception as error:  # noqa: BLE001 -- advice.fail's
            r, failed = None, error
        files = {name: Path(name).read_text(encoding="utf-8")
                 if Path(name).exists() else None for name in ("fx.txt", "fx.log")}
        headers = {}
        for f in sorted(Path().glob("*.fits")):
            h = fits.getheader(f)
            cards = {k: h.cards[k].image[10:].split("/")[0].strip()
                     for k in ("HJD", "MJD-OBS", "VOBS", "VHELIO") if k in h}
            if cards:
                headers[f.stem] = cards
    finally:
        os.chdir(here)
    return r, failed, files, headers


@pytest.mark.parametrize("case", [c for c in CASES if c != "lorentz"])
def test_fxcor_is_iraf_s(case, tmp_path_factory):
    r, failed, files, headers = _run(case, tmp_path_factory)
    gold = GOLD[case]
    err = gold["err.txt"] or ""
    crash = CRASH.search(err)
    if crash:
        assert failed is not None and crash.group(1) in str(failed)
        return
    assert failed is None, failed
    for name in ("fx.txt", "fx.log"):
        assert _mask(files[name]) == _mask(gold[name]), name
    out = "\n".join(r.stdout) + ("\n" if r.stdout else "")
    assert _mask(out) == _mask(gold["out.txt"] or "")
    assert [w.message for w in r.warnings] == [ln.strip() for ln in err.splitlines()
                                               if ln.strip()]
    assert sorted(headers) == sorted(gold["headers"])
    for image, cards in gold["headers"].items():
        for key, text in cards.items():
            assert float(headers[image][key]) == pytest.approx(float(text), rel=1e-14,
                                                               abs=1e-8), (image, key)


def test_the_lorentzian_takes_the_real_branch(tmp_path_factory):
    """IRAF 2.18 dies here (its double branch has no Lorentzian); harwood fits it
    by the REAL branch, near the Gaussian's velocity."""
    assert "segmentation violation" in GOLD["lorentz"]["err.txt"]
    r, failed, files, _ = _run("lorentz", tmp_path_factory)
    assert failed is None
    row = r.data["correlations"][0]
    assert row["vhelio"] == pytest.approx(337.756, abs=1.0)
    assert "BNS/lor" in files["fx.txt"]
    assert "# FWHM" in files["fx.log"]


def test_fftpack_is_iraf_s():
    """core/fftpack.py against IRAF's FFTPACK compiled by its f2c, bit for bit."""
    import numpy as np

    from harwood.core import fftpack

    gold = np.load(Path(__file__).parent / "data" / "fftpack" / "fftpack.npz")
    for k in range(1, 12):
        n = 2 ** k
        for mode, fn, plan in (("f", fftpack.rfftf, fftpack.rffti),
                               ("b", fftpack.rfftb, fftpack.rffti),
                               ("c", fftpack.cfftf, fftpack.cffti)):
            x = gold[f"{mode}{n}_in"].copy()
            fn(x, plan(n))
            assert np.array_equal(x.view(np.uint32), gold[f"{mode}{n}_out"].view(np.uint32)), \
                (mode, n)
