"""crmedian, craverage, crnebula, crgrow, crfix, credit and crcombine against IRAF 2.18's: the
type and the pixels of every image and mask they write.

tests/data/iraf_crclean holds the images (cr_inputs.py), the cases (cr_cases.py) and IRAF's
answers (run.py -> crclean.npz, hashes.json). What differs on purpose is said where it is
tested.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import crclean, dq, mef, plio
from harwood.core.registry import get_class, get_task

HERE = Path(__file__).parent / "data" / "iraf_crclean"
GOLD = np.load(HERE / "crclean.npz")
HASHES = json.loads((HERE / "hashes.json").read_text())
sys.path.insert(0, str(HERE))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"crclean_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES, KEYS = _load("cr_cases").CASES, _load("cr_cases").KEYS
digest = _load("run").digest
#: Read as integers, or as doubles: IRAF writes the images it measures in the input's type.
OTHER = {c for c in CASES if c.endswith(("_s", "_d"))} - {"fix_s"}


@pytest.fixture(scope="session")
def fresh(tmp_path_factory):
    where = tmp_path_factory.mktemp("crclean")
    _load("cr_inputs").write(where)
    return where


@pytest.fixture
def folder(fresh, tmp_path, monkeypatch):
    import shutil

    for path in fresh.iterdir():
        if path.stem != "big":
            shutil.copy(path, tmp_path)
    for name in ("grow", "flat", "line"):
        plio.write(tmp_path / f"{name}.pl", fits.getdata(fresh / f"{name}.fits").astype(int))
    shutil.copy(fresh / "oldmask.fits", tmp_path / "old.fits")
    (tmp_path / "keys.cur").write_text(KEYS)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run(case: str, fresh=None, **more):
    task, params = CASES[case]
    params = dict(params) | more
    if task != "crgrow":
        params.setdefault("format", "iraf")
    if params["input"] == "big":
        params["input"] = str(fresh / "big.fits")
    if task in ("credit", "crcombine"):
        params["input"] = params["input"].split(",")
        params["output"] = "o.fits"
    if task == "crcombine":
        params["masktype"] = "none"
    return get_task(task).run(**params)


def _wanted(case: str) -> dict:
    found = {k.split(".")[1]: GOLD[k] for k in GOLD.files if k.split(".")[0] == case}
    return found | {k.split(".")[1]: v for k, v in HASHES.items() if k.split(".")[0] == case}


def _file(folder, name: str) -> np.ndarray:
    name = {"m1": "m", "old1": "old"}.get(name, name)
    path = folder / f"{name}.pl"
    if name == "grow" or (path.exists() and not (folder / f"{name}.fits").exists()):
        return plio.read(path)[0]
    return fits.getdata(folder / f"{name}.fits")


@pytest.mark.parametrize("case", [c for c in CASES if c not in OTHER and "old" not in c
                                  and c not in ("grow_flat3", "grow_line")])
def test_every_image_is_irafs(folder, fresh, case):
    _run(case, fresh)
    wanted = _wanted(case)
    assert wanted
    for name, theirs in wanted.items():
        ours = _file(folder, name)
        if isinstance(theirs, str):
            assert digest(ours) == theirs, name
            continue
        np.testing.assert_array_equal(ours, theirs, err_msg=name)
        if name == "o" and ours.dtype.kind == "f":
            assert ours.dtype.itemsize == theirs.dtype.itemsize


@pytest.mark.parametrize("task", ["med", "avg", "neb"])
def test_integers_are_measured_in_real(folder, task):
    """IRAF writes the median, the sigma and the residual of a short image as shorts, without
    their fractions, and crnebula goes on from those."""
    case = f"{task}_s"
    _run(case)
    wanted, image = _wanted(case), fits.getdata("s.fits")
    out = _file(folder, "o")
    if task == "neb":
        assert (out == image).mean() > 0.9
        assert (wanted["o"] == 0).mean() > 0.9      # IRAF's is empty where nothing was hit
    else:
        np.testing.assert_array_equal(np.trunc(out), wanted["o"])
        np.testing.assert_array_equal(_file(folder, "m"), wanted["m1"])
        np.testing.assert_array_equal(np.trunc(_file(folder, "sig")), wanted["sig"])
    for name in {"med": ("med",), "avg": ("avg",), "neb": ("res",)}[task]:
        np.testing.assert_array_equal(np.trunc(_file(folder, name)), wanted[name])


@pytest.mark.parametrize("task", ["med", "avg", "neb"])
def test_doubles_keep_what_is_not_touched(folder, task):
    """IRAF passes them through single precision; crnebula writes zeros."""
    case = f"{task}_d"
    _run(case)
    wanted, image, out = _wanted(case), fits.getdata("d.fits"), _file(folder, "o")
    hit = out != image
    if task == "neb":
        assert not wanted["o"][~hit].any()
        np.testing.assert_allclose(out[hit], wanted["o"][hit], rtol=1e-6)
    else:
        np.testing.assert_allclose(out, wanted["o"], rtol=1e-6)
    np.testing.assert_array_equal(_file(folder, "m") != 0, wanted["m1"] != 0) \
        if task != "avg" else np.testing.assert_array_equal(_file(folder, "m"), wanted["m1"])


@pytest.mark.parametrize("case", [c for c in CASES if c.startswith("old")])
def test_a_mask_that_exists_is_respected(folder, case):
    """The image is IRAF's. The background is not: IRAF looks at the mask of one pixel for a
    whole line of it. Nor is the mask, of which IRAF keeps only the first line."""
    before = fits.getdata("old.fits").astype(int)
    _run(case)
    wanted, after = _wanted(case), _file(folder, "old").astype(int)
    np.testing.assert_array_equal(after[before != 0] != 0, True)
    if "crgrow" not in CASES[case][1]:
        np.testing.assert_array_equal(after[before != 0], before[before != 0])
        if case in ("old", "oldsig"):
            np.testing.assert_array_equal(after[0], wanted["old1"][0])
    assert {4, 6} <= set(np.unique(after))
    params = CASES[case][1]
    given = {k: params[k] for k in ("navg", "nrej", "nbkg", "nsig", "var0", "var1")
             if k in params}
    data = fits.getdata("a.fits")
    average, ground, sigma = crclean.craverage(data, before, as_iraf=True, **given)
    known = (average != crclean.INDEF) & (ground != crclean.INDEF)
    found = {"avg": np.where(known, average - ground, 0).astype(np.float32)}
    _, low, high = crclean.judge(data, average, ground, sigma, before, params.get("navg", 5),
                                 10.0, 5.0, 10.0, 5.0)
    found["o"] = np.where(low | high, average, data)
    if case == "oldsig":
        found["sig"] = np.where(sigma == crclean.INDEF, 0, sigma).astype(np.float32)
    for name, ours in found.items():
        theirs = wanted[name]
        assert digest(ours) == (theirs if isinstance(theirs, str) else digest(theirs)), name


@pytest.mark.parametrize("case", ["grow_flat3", "grow_line"])
def test_a_mask_of_few_lines_grows(folder, case):
    """IRAF does nothing to a mask with no more lines than the radius."""
    _, params = CASES[case]
    mask = plio.read(params["input"])[0]
    _run(case)
    np.testing.assert_array_equal(_wanted(case)["o"], mask)
    np.testing.assert_array_equal(
        crclean.grow(mask, params["radius"], as_iraf=True), mask)
    ours = _file(folder, "o")
    assert (ours[mask != 0] != 0).all() and (ours != 0).sum() > (mask != 0).sum()


def test_the_variance_and_the_dq_say_what_was_done(folder):
    data, header, _, _ = mef.load("a.fits")
    var = np.full(data.shape, 4.0)
    quality = dq.empty(data.shape)
    quality[3, 3] = dq.SATURATED
    mef.save("in.fits", data, header, var, quality)
    get_task("crmedian").run(input="in.fits", output="out.fits", crmask="m.pl", lsigma=5.0)
    out, _, var, quality = mef.load("out.fits")
    hit = plio.read("m.pl")[0] != 0
    np.testing.assert_array_equal(hit, (quality & (dq.COSMIC_RAY | dq.BAD_PIXEL)) != 0)
    assert quality[3, 3] & dq.SATURATED
    assert ((quality & dq.BAD_PIXEL) != 0).any()        # the pixels that were 0
    np.testing.assert_array_equal(out[~hit], data[~hit])
    assert np.isfinite(var).all()


def test_the_mask_a_keyword_names(folder):
    result = get_task("craverage").run(input="a", output="", crmask="!CRM", var0=40.0)
    assert [Path(p).name for p in result.outputs] == ["oldmask.fits"]
    with pytest.raises(ValueError, match="no NONE keyword"):
        get_task("craverage").run(input="a", output="", crmask="!NONE")


def test_an_image_smaller_than_the_square(folder):
    """IRAF takes the sigma from memory nobody wrote."""
    _, sigma = crclean.crmedian(fits.getdata("small.fits"))
    assert np.unique(sigma).size == 1 and 3 < sigma[0, 0] < 200


def test_what_is_refused(folder):
    with pytest.raises(ValueError, match="no output"):
        get_task("crmedian").run(input="a", output="")
    with pytest.raises(ValueError, match="smaller than the median"):
        get_task("crmedian").run(input="small", output="o", ncmed=41)
    with pytest.raises(ValueError, match="has 1 axes"):
        get_task("craverage").run(input="line.fits", output="o")
    with pytest.raises(ValueError, match="no pixels between"):
        get_task("crnebula").run(input="a", output="o", rin=6.0, rout=2.0)
    with pytest.raises(ValueError, match="do not match"):
        get_task("crfix").run(input="a,b", output="o", crmask="oldmask")


def test_nrej_says_where_it_stops(folder):
    result = get_task("craverage").run(input="a", output="o", nrej=4, var0=40.0)
    assert any("--nrej 4 was taken as 1" in str(w) for w in result.warnings)
    result = get_task("craverage").run(input="a", output="o", nrej=1, var0=40.0)
    assert not any("nrej" in str(w) for w in result.warnings)


def test_two_images_two_masks_and_pl(folder):
    result = get_task("crmedian").run(input="a,b", output="a2,b2", crmask="am.pl,bm")
    assert {Path(p).name for p in result.outputs} == {"a2.fits", "b2.fits", "am.pl", "bm.fits"}
    assert len(result.data["rows"]) == 2


def test_the_two_that_are_other_tasks():
    assert get_class("credit").Params is get_class("imedit").Params
    assert get_class("crcombine").defaults["reject"] == "crreject"
    with pytest.raises(ValueError, match="gain and rdnoise"):
        get_task("crcombine").run(input=["a", "b"], output="c.fits")
