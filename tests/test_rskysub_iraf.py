"""rskysub against IRAF 2.18's: every pixel of the outputs, the masks, the scale factors and
what it says.

tests/data/iraf_rskysub holds the exposures (rsk_inputs.py), the cases (rsk_cases.py) and
IRAF's answers (run.py -> rskysub.npz, index.json), of a program with three faults of its masks
mended (run.py says which).
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import plio, rskysub
from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_rskysub"
GOLD = np.load(HERE / "rskysub.npz")
PIXELS, MASKS = GOLD["pixels"], GOLD["masks"]
INDEX = json.loads((HERE / "index.json").read_text(encoding="utf-8"))
SHAPE = (32, 40)
SIZE = 32 * 40


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load("rsk_cases").CASES
OUTPUTS, MASKED, a, b = {}, {}, 0, 0
for _name, (_images, _) in CASES.items():
    _entry = INDEX[_name]
    for _k in _entry["outputs"]:
        OUTPUTS[_name, _k] = PIXELS[a:a + SIZE].reshape(SHAPE)
        a += SIZE
    for _k in range(1, _images.count(",") + 2):
        for _key, _prefix in (("omasks", "k"), ("holes", "h")):
            if _k in _entry[_key]:
                MASKED[_name, f"{_prefix}{_k}.pl"] = MASKS[b:b + SIZE].reshape(SHAPE)
                b += SIZE
#: Where IRAF stops, or keeps the ratio of two images in pixels of 16 bits.
APART = ("few", "scale-nokey", "masks-one-median", "omasks-statsec", "short", "short-median")
SAME = [c for c in CASES if c not in APART]


@pytest.fixture(scope="session")
def fresh(tmp_path_factory):
    where = tmp_path_factory.mktemp("rskysub")
    _load("rsk_inputs").write(where)
    return where


@pytest.fixture
def folder(fresh, tmp_path, monkeypatch):
    for item in fresh.iterdir():
        shutil.copy(item, tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def names(images: str, prefix: str) -> str:
    return ",".join(f"{prefix}{k}" for k in range(1, images.count(",") + 2))


def run(name: str, **more):
    images, given = CASES[name]
    p = {}
    for key, value in given.items():
        if isinstance(value, str):
            value = {"yes": True, "no": False, "INDEF": None}.get(value, value)
        if isinstance(value, str):
            value = value.format(o=names(images, "k"), h=names(images, "h"))
        p[key] = value
    p.update(more)
    return get_task("rskysub").run(
        input=[f"{i}.fits" for i in images.split(",")],
        output=",".join(f"{o}.fits" for o in names(images, "o").split(",")),
        format="iraf", **p)


@pytest.mark.parametrize("name", SAME)
def test_the_same_as_iraf(name, folder):
    images, params = CASES[name]
    entry = INDEX[name]
    result = run(name)
    blank = params.get("blank", 0.0)
    for k, sub in zip(entry["outputs"], entry["subs"], strict=True):
        with fits.open(f"o{k}.fits") as hdul:
            data, header = hdul[0].data, hdul[0].header
        gold = OUTPUTS[name, k].copy()
        raw = fits.getdata(f"{images.split(',')[k - 1]}.fits")
        if "imasks" in params:
            # Where there is no sky IRAF takes blank from the image; its help says the
            # output is blank.
            hole = gold == raw - np.float32(blank)
            assert (data[hole] == blank).all()
            gold[hole] = blank
        np.testing.assert_array_equal(data, gold)
        assert header[params.get("skysub", "SKYSUB")].split()[-1] == sub.split()[-1]
    for k, scale in enumerate(entry["scales"]):
        header = fits.getheader(f"{images.split(',')[k]}.fits")
        assert header[params.get("skyscale", "SKYSCALE")] == pytest.approx(scale, rel=1e-9)
    for (case, file), gold in MASKED.items():
        if case == name:
            np.testing.assert_array_equal(plio.read(file)[0], gold)
    said = [line.replace(".fits", "").replace(".pl", "") for line in result.stdout or []]
    assert said == [line.replace(".pl", "") for line in entry.get("said", [])]


def test_integers_are_not_kept_as_integers(folder):
    """IRAF writes the image over its sky, some 1.0, in the pixels of the input, 16 bits, and
    takes the median of that."""
    run("short")
    for k in (1, 4, 7):
        own = fits.getdata(f"o{k}.fits")
        assert own.dtype.kind == "f" and own.dtype.itemsize == 4
        assert np.abs(own - OUTPUTS["short", k]).max() > 1
    for k in range(1, 8):
        with fits.open(f"s{k}.fits") as hdul:
            fits.PrimaryHDU(hdul[0].data.astype("f4")).writeto(f"a{k}.fits", overwrite=True)
    get_task("rskysub").run(input=[f"a{k}.fits" for k in range(1, 8)],
                            output=",".join(f"p{k}.fits" for k in range(1, 8)))
    for k in (1, 4, 7):
        with fits.open(f"p{k}.fits") as hdul:
            data = next(h.data for h in hdul if h.data is not None)
        np.testing.assert_array_equal(fits.getdata(f"o{k}.fits"), data)


def test_one_mask_for_all_with_a_median(folder):
    """IRAF stops at the second image."""
    assert INDEX["masks-one-median"]["outputs"] == [1]
    run("masks-one-median")
    own, gold = fits.getdata("o1.fits"), OUTPUTS["masks-one-median", 1]
    good = plio.read("m1.pl")[0] == 0
    np.testing.assert_array_equal(own[good], gold[good])
    assert Path("o7.fits").exists()


def test_omasks_with_a_section(folder):
    run("omasks-statsec")
    assert Path("k7.pl").exists() and Path("o7.fits").exists()


def test_refusals(folder):
    with pytest.raises(ValueError, match="too few images"):
        run("few")
    with pytest.raises(ValueError, match="no number in NOFAC"):
        run("scale-nokey")
    with pytest.raises(ValueError, match="Too many rejected"):
        run("plain", nlorej=2, nhirej=1)
    with pytest.raises(ValueError, match="mask and image lists"):
        run("plain", imasks="m1.pl,m2.pl")
    with pytest.raises(ValueError, match="is one of the input"):
        get_task("rskysub").run(input=["a1.fits", "a2.fits", "a3.fits", "a4.fits"],
                                output="o1.fits,a2.fits,o3.fits,o4.fits")
    with pytest.raises(ValueError, match="scale factor of a1.fits is 0"):
        run("plain", scale="0")
    assert not list(folder.glob("o*.fits"))


def test_only_the_scale(folder):
    result = get_task("rskysub").run(input=["a1.fits", "a2.fits"], output="")
    assert [r["scale"] for r in result.data["rows"]] == pytest.approx(
        INDEX["plain"]["scales"][:2], rel=1e-6)
    assert fits.getheader("a1.fits")["SKYSCALE"] == INDEX["plain"]["scales"][0]


def test_no_rescale_and_no_resubtract(folder):
    run("plain")
    first = {k: fits.getdata(f"o{k}.fits").copy() for k in range(1, 8)}
    for k in (2, 5):
        Path(f"o{k}.fits").unlink()
    result = run("plain", rescale=False, resubtract=False)
    assert sum("Using precomputed value" in s for s in result.stdout) == 7
    assert sum("already exists" in s for s in result.stdout) == 5
    np.testing.assert_array_equal(fits.getdata("o2.fits"), first[2])
    # The sum starts at another exposure, and rounds otherwise.
    np.testing.assert_allclose(fits.getdata("o5.fits"), first[5], atol=0.01)


def test_masks_by_keyword(folder):
    run("masks-used")
    named = {k: fits.getdata(f"o{k}.fits").copy() for k in range(1, 8)}
    run("masks-used", imasks="!BPM")
    for k, data in named.items():
        np.testing.assert_array_equal(fits.getdata(f"o{k}.fits"), data)


def test_holes_are_told(folder):
    result = run("masks")
    assert any("12 pixels of o1.fits have no sky" in str(w) for w in result.warnings)
    run("masks-holes")
    assert fits.getheader("o1.fits")["HOLES"] == "h1.pl"


def test_window():
    # The help's example: 25 images, 6 combined.
    assert rskysub.window(1, 25, 6, 3) == (1, 4)
    assert rskysub.window(13, 25, 6, 3) == (10, 16)
    assert rskysub.window(25, 25, 6, 3) == (22, 25)
