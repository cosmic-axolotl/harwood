"""obsutil's small tasks (bitcount, findgain, shutcor, pairmass) against what IRAF 2.18 prints.

tests/data/iraf_obsutil holds the images (obs_inputs.py), the cases (obs_cases.py) and IRAF's
answers (run.py -> index.json). Where IRAF errs there is a test of what harwood does instead.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import obsutil
from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_obsutil"
INDEX = json.loads((HERE / "index.json").read_text(encoding="utf-8"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load("obs_cases").CASES
NUMBER = re.compile(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?")
#: A 32-bit image is counted in 64 bits, a cube's percentages are of its first plane, and
#: shutcor measures the whole image whatever the section.
DIFFERS = {"shutcor-section", "bitcount-i", "bitcount-i-noleft", "bitcount-cube",
           "bitcount-cube-noleft"}


@pytest.fixture(scope="session")
def fresh(tmp_path_factory):
    where = tmp_path_factory.mktemp("obsutil")
    _load("obs_inputs").write(where)
    return where


@pytest.fixture
def folder(fresh, monkeypatch):
    monkeypatch.chdir(fresh)
    return fresh


def _run(name: str):
    task, args, params = CASES[name]
    params = {k: {"yes": True, "no": False}.get(v, v) for k, v in params.items()}
    if task == "findgain":
        params |= dict(zip(("flat1", "flat2", "zero1", "zero2"), args, strict=True))
    elif task != "pairmass":
        params["images"] = list(args)
    else:
        system = str(params.get("timesys", "standard")).lower()
        params |= {"timesys": system.replace("siderial", "sidereal"),
                   "ra": str(params["ra"]), "dec": str(params["dec"]),
                   "epoch": None if params["epoch"] == "INDEF" else params["epoch"]}
    result = get_task(task).run(**params)
    # IRAF writes the names as they were given, with no .fits.
    result.stdout = [line.replace(".fits", "") for line in result.stdout or []]
    return result


def _of(tasks, skip=()):
    return [n for n, (t, _, _) in CASES.items()
            if t in tasks and n not in skip and INDEX[n].get("said") and n not in DIFFERS]


@pytest.mark.parametrize("name", _of(("bitcount",), ("bitcount-nofile",)))
def test_the_bits_are_irafs(folder, name):
    assert "\n".join(_run(name).stdout).split() == "\n".join(INDEX[name]["said"]).split()


@pytest.mark.parametrize("name", _of(("findgain",)))
def test_the_gain_is_irafs(folder, name):
    assert [line.rstrip() for line in _run(name).stdout] == INDEX[name]["said"]


@pytest.mark.parametrize("name", _of(("shutcor",), ("shutcor-three", "shutcor-zero")))
def test_the_shutter_is_irafs(folder, name):
    """IRAF fits in single precision: the last digits of what it says of the fit are its
    rounding. The correction is the same to its three places."""
    # IRAF says every image after the first with FLATCOR, and the first, is flat fielded.
    theirs = [x for x in INDEX[name]["said"] if "flat fielded" not in x]
    ours = [x for x in _run(name).stdout if "flat fielded" not in x]
    pick = [next(x for x in text if x.startswith("Shutter")) for text in (ours, theirs)]
    assert pick[0] == pick[1]
    if CASES[name][2].get("verbose") == "no":
        return
    start = [next(k for k, x in enumerate(text) if "intercept" in x)
             for text in (ours, theirs)]
    a = [float(n) for x in ours[start[0]:start[0] + 6] for n in NUMBER.findall(x)]
    b = [float(n) for x in theirs[start[1]:start[1] + 6] for n in NUMBER.findall(x)]
    # The F of a line this good is 1 over what single precision leaves of 1 - r^2.
    assert a[:5] == pytest.approx(b[:5], rel=5e-3)
    rows = [[[float(n) for n in x.split()][:3] for x in text if re.match(r"\s+\d+\.\s", x)]
            for text in (ours, theirs)]
    np.testing.assert_allclose(rows[0], rows[1], rtol=2e-5)


@pytest.mark.parametrize("name", _of(("pairmass",)))
def test_the_airmass_is_irafs(folder, name):
    """The start and the end of a UT day are the same hour of the site's clock, and IRAF
    lists the two in whatever order its sort leaves them."""
    ours, theirs = _run(name).stdout, INDEX[name]["said"]
    if "Siderial" in name:
        theirs = [x.replace("Siderial", "Sidereal") for x in theirs]
    assert ours[:5] == theirs[:5]
    assert sorted(ours[5:]) == sorted(theirs[5:])


def test_what_iraf_refuses_is_refused(folder):
    for name, why in (("bitcount-f", "aren't integers"), ("bitcount-nofile", "not found"),
                      ("findgain-same", "no gain"), ("shutcor-three", "minimum of four"),
                      ("shutcor-zero", "zero exposure"),
                      ("shutcor-overscan", "not overscan corrected")):
        with pytest.raises(Exception, match=why):
            _run(name)


@pytest.mark.parametrize("left", [True, False])
def test_the_bits_of_32_bit_numbers_and_of_cubes(folder, left):
    for name in ("i", "cube", "s"):
        data = fits.getdata(folder / f"{name}.fits").astype("i4" if name == "i" else "i2")
        row = get_task("bitcount").run(images=[name], leftzeroes=left).data["rows"][0]
        width = 8 * data.dtype.itemsize
        texts = [np.binary_repr(int(v), width) for v in data.ravel()]
        if not left:
            texts = [x.lstrip("0") for x in texts]
        ones = [sum(len(x) > b and x[-1 - b] == "1" for x in texts) for b in range(width)]
        zeros = [sum(len(x) > b and x[-1 - b] == "0" for x in texts) for b in range(width)]
        assert (row["zeros"], row["ones"]) == (zeros, ones)


def test_a_stuck_bit_is_told(folder):
    result = get_task("bitcount").run(images=["odd"])
    assert any("bit 0 always 1" in str(w) for w in result.warnings)
    assert not get_task("bitcount").run(images=["s2"]).warnings


def test_only_the_flattened_image_is_said_to_be(folder):
    result = _run("shutcor-mode")
    assert [x for x in result.stdout if "flat fielded" in x] == ["t3 is flat fielded"]


def test_the_section_is_what_is_measured(folder):
    assert INDEX["shutcor-section"]["said"] == INDEX["shutcor-mode"]["said"]
    result = _run("shutcor-section")
    levels = [row["level"] for row in result.data["rows"]]
    assert levels != [row["level"] for row in _run("shutcor-mode").data["rows"]]
    assert result.data["correction"] == pytest.approx(0.12, abs=0.03)


def test_flats_of_different_light_are_told(folder):
    result = get_task("findgain").run(flat1="t1", flat2="t6", zero1="ze1", zero2="ze2")
    assert any("levels are" in str(w) for w in result.warnings)


def test_a_line_through_the_origin_has_no_correction():
    fit = obsutil.line_fit([1, 2, 3, 4], [2, 4, 6, 8])
    assert obsutil.shutter(fit) == (0.0, 0.0) and fit["ftest"] is None


def test_the_plot_is_the_list(folder, tmp_path):
    file = tmp_path / "p.svg"
    params = dict(ra="17:17:06.7", dec="43:08:10", year=1992, month=7, day=5, epoch=1950.0,
                  observatory="kpno")
    result = get_task("pairmass").run(**params, device=str(file))
    assert result.outputs == [file] or [str(x) for x in result.outputs] == [str(file)]
    assert "Airmass for 7/5/1992" in file.read_text(encoding="utf-8")
    for bad in ({"ra": "25"}, {"dec": "-91"}, {"month": 2, "day": 30},
                {"observatory": "nowhere"}):
        with pytest.raises(Exception, match="not a|no day|no observatory"):
            get_task("pairmass").run(**(params | bad))
