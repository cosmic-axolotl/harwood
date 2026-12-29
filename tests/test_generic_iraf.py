"""flat1d, normalize, normflat and darksub against IRAF 2.18's, pixel for pixel.

tests/data/iraf_generic holds the images (ge_inputs.py), the cases (ge_cases.py) and IRAF's
answers (run.py -> generic.json). Where IRAF is wrong the test puts its mistake back, and
another says what the right answer is."""

from __future__ import annotations

import base64
import importlib.util
import json
import re
import zlib
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import dq, fit1d
from harwood.core.registry import get_task
from harwood.tasks import generic

HERE = Path(__file__).parent / "data" / "iraf_generic"
GOLD = json.loads((HERE / "generic.json").read_text(encoding="utf-8"))
f32 = np.float32


def _load(name: str, where: Path = HERE):
    spec = importlib.util.spec_from_file_location(f"generic_{name}", where / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load("ge_cases").CASES
near = _load("near", Path(__file__).parent)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    _load("ge_inputs").write(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run(case: str, **more):
    task, params = CASES[case]
    params = {k: v for k, v in (params | more).items() if k != "keeplog"}
    if task == "normalize":                             # IRAF writes over them
        names = params["images"].split(",")
        params["output"] = ",".join(f"{n}.fits" for n in names)
        params["images"] = params["output"]
    if task == "flat1d":
        params |= {k: [params[k]] for k in ("input", "output")}
    else:
        params["format"] = "iraf"
    if task == "darksub":
        params.setdefault("pixtype", "")
    return get_task(task).run(**params)


def _pixels(image: dict) -> np.ndarray:
    kind = {16: ">i2", 32: ">i4", -32: ">f4"}[image["bitpix"]]
    return np.frombuffer(zlib.decompress(base64.b64decode(image["data"])),
                         kind).reshape(image["shape"])


def _same(case: str, atol: float = 0.0, rtol: float = 0.0) -> None:
    for name, wanted in GOLD[case]["images"].items():
        with fits.open(name, do_not_scale_image_data=True) as hdul:
            hdu = next(h for h in hdul if h.data is not None)
            ours, head = np.array(hdu.data), hdu.header
            level = head.get("CCDMEAN", hdul[0].header.get("CCDMEAN"))
        assert (head["BITPIX"], head.get("BZERO")) == (wanted["bitpix"], wanted["bzero"])
        assert level == wanted["ccdmean"], name
        theirs = _pixels(wanted)
        if atol or rtol:
            np.testing.assert_allclose(ours.astype(float), theirs.astype(float), atol=atol,
                                       rtol=rtol, err_msg=f"{case} {name}")
        else:
            np.testing.assert_array_equal(ours, theirs, err_msg=f"{case} {name}")


def _log(lines) -> list[str]:
    """The log without its hours, and its numbers as numbers."""
    text = " ".join(" ".join(line.split()) for line in lines
                    if not re.match(r"\w{3} \d\d:\d\d:\d\d \d\d-", line))
    return [w if not re.fullmatch(r"-?\d+\.?\d*", w) else f"{float(w):.7g}"
            for w in text.split()]


# ------------------------------------------------------------------ flat1d

@pytest.mark.parametrize("case", [c for c in CASES if c.startswith("f1_")
                                  and c not in ("f1_slits", "f1_noext", "f1_dips")])
def test_flat1d_as_iraf(folder, case):
    result = _run(case)
    assert GOLD[case]["images"] and not result.warnings
    _same(case)


def test_a_fit_that_dips_below_minflat(folder, monkeypatch):
    """No pixel of the lamp is negative, and the fit is: IRAF's flat is negative there."""
    theirs = _pixels(GOLD["f1_dips"]["images"]["out.fits"])
    assert theirs.min() < 0
    _run("f1_dips")
    ours = fits.getdata("out.fits", memmap=False)      # written over below: Windows
    assert ours.min() > 0
    np.testing.assert_array_equal(ours[ours != 1], theirs[ours != 1])
    monkeypatch.setattr(fit1d, "_over", lambda line, fit, minflat: (
        line / fit if line.min() >= minflat else np.where(fit < minflat, f32(1), line / fit)))
    _run("f1_dips")
    _same("f1_dips")


@pytest.mark.parametrize("case", ["f1_slits", "f1_noext"])
def test_slits_go_into_one_flat(folder, case):
    """The second example of flat1d's manual: IRAF 2.18 writes the first slit and refuses
    the second, which 'would overwrite existing image'."""
    assert "overwrite" in GOLD[case]["err"][0]
    result = _run(case)
    ours, theirs = fits.getdata("sl.fits"), _pixels(GOLD[case]["images"]["sl.fits"])
    np.testing.assert_array_equal(ours[:19], theirs[:19])
    assert (theirs[19:] == 1).all() and (ours[33:] == 1).all()
    assert ours[19:33].std() > 0.005
    assert [Path(p).name for p in result.outputs] == ["sl.fits"]


def test_a_flat_takes_the_pixels_and_not_the_lamp(folder):
    """A lamp that is a smooth curve times a flat gives the flat back."""
    rng = np.random.default_rng(2)
    flat = 1 + rng.normal(0, 0.01, (12, 300))
    x = np.linspace(-1, 1, 300)
    fits.writeto("lamp.fits", (5000 * (1 + 0.4 * x - 0.3 * x ** 2) * flat).astype(f32))
    get_task("flat1d").run(input=["lamp.fits"], output=["ff"],
                           function="legendre", order=3)
    assert np.std(fits.getdata("ff.fits") / flat - 1) < 0.002


# ------------------------------------------------------- normalize, normflat

@pytest.mark.parametrize("case", [c for c in CASES if c.startswith("no_") and c != "no_zero"])
def test_normalize_as_iraf(folder, case):
    _run(case)
    _same(case)
    assert _log(Path("log.txt").read_text().splitlines()) == _log(GOLD[case]["log"])


def test_an_image_with_a_level_of_0(folder):
    before = Path("quartz.fits").read_bytes()
    result = _run("no_zero")
    assert "Cannot normalize" in str(result.warnings[0]) and not result.outputs
    assert Path("quartz.fits").read_bytes() == before
    with pytest.raises(ValueError, match="Cannot normalize"):
        _run("nf_norm", norm=0.0)


def _irafs_floor(data, low, level, pixtype):
    """imreplace in the image's own type, and then the division."""
    fill = f32(np.trunc(level)) if pixtype in ("short", "int") else f32(level)
    return np.where(low, fill, data) / f32(level)


@pytest.mark.parametrize("case", [c for c in CASES if c.startswith("nf_")])
def test_normflat_as_iraf(folder, monkeypatch, case):
    monkeypatch.setattr(generic, "_above", lambda minflat: minflat)
    monkeypatch.setattr(generic, "_floored", _irafs_floor)
    _run(case)
    _same(case)
    assert _log(Path("log.txt").read_text().splitlines()) == _log(GOLD[case]["log"])


def test_a_low_pixel_is_1_in_whole_counts_too(folder):
    data = fits.getdata("quartzs.fits")
    low = data <= 1000
    theirs = _pixels(GOLD["nf_edge"]["images"]["flat.fits"])
    assert (theirs[low] < 1).all()
    result = _run("nf_edge")
    ours = fits.getdata("flat.fits")
    assert (ours[low] == 1).all()
    # Those equal to minflat are replaced, so they are not in the mean.
    assert (data == 1000).any()
    assert result.data["level"] == pytest.approx(data[data > 1000].mean(), rel=1e-6)


def test_bad_pixels_are_not_in_the_level(folder):
    data = np.full((20, 20), 100, f32)
    data[5, 5] = 60000
    quality = np.zeros(data.shape, np.uint16)
    quality[5, 5] = dq.BAD_PIXEL
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data, name="SCI"),
                  fits.ImageHDU(data, name="VAR"),
                  fits.ImageHDU(quality, name="DQ")]).writeto("q.fits")
    result = get_task("normflat").run(image="q.fits", flatfield="ff")
    assert result.data["level"] == 100
    with fits.open("ff.fits") as hdul:
        assert hdul["VAR"].data[0, 0] == pytest.approx(0.01)
        assert hdul["DQ"].data[5, 5]


def test_sections_that_say_nothing(folder):
    task = get_task("normflat")
    with pytest.raises(ValueError, match="cannot read the section"):
        task.run(image="quartz.fits", flatfield="ff", sample_section="[a:b]")
    with pytest.raises(ValueError, match="no pixel"):
        task.run(image="quartz.fits", flatfield="ff", minflat=1e6)


# ----------------------------------------------------------------- darksub

@pytest.mark.parametrize("case", ["da_plain", "da_real", "da_same", "da_place", "da_sreal",
                                  "da_sdark"])
def test_darksub_as_iraf(folder, case):
    """To the last bits: IRAF scales the dark it had scaled for the image before."""
    result = _run(case)
    _same(case, atol=3e-4)       # the dark's pixel of 9000; the others, 3e-5
    near.same(_log(result.data["text"]), _log(GOLD[case]["out"]), case)


@pytest.mark.parametrize("case", ["da_short", "da_ushort"])
def test_darksub_in_whole_counts(folder, monkeypatch, case):
    """IRAF truncates the dark: with 0.075 of 40 counts it takes 2.5 off instead of 3."""
    monkeypatch.setattr(generic, "_less",
                        lambda data, dark, pixtype: np.trunc(data) - np.trunc(dark))
    _run(case)
    _same(case)
    monkeypatch.undo()
    monkeypatch.chdir(folder)
    _run(case)
    dark, bias = fits.getdata("dark.fits"), []
    for name in GOLD[case]["images"]:
        source = {"t1.fits": "s1" if case == "da_short" else "u1", "t2.fits": "s2"}[name]
        seconds = fits.getval(f"{source}.fits", "EXPTIME")
        true = fits.getdata(f"{source}.fits") - dark * (seconds / 600)
        ours = fits.getdata(name)
        assert np.abs(ours - true).max() <= 0.5001
        shift = 32768 if case == "da_ushort" else 0
        bias.append((_pixels(GOLD[case]["images"][name]).astype(float) + shift
                     - true).mean())
    assert max(bias) > 0.4


def test_whole_counts_do_not_wrap(folder):
    fits.writeto("low.fits", np.full((30, 25), 5, np.uint16),
                 fits.Header({"EXPTIME": 600.0}))
    get_task("darksub").run(input="low", output="t", darkimage="dark", pixtype="")
    assert fits.getdata("t.fits").max() == 0


def test_images_without_a_time_are_left_out(folder):
    result = _run("da_missing")
    assert [Path(p).name for p in result.outputs] == ["b1.fits", "b4.fits"]
    assert "none not found" in str(result.warnings[0])
    assert "zero is zero" in str(result.warnings[1])
    _same("da_missing", atol=7e-5)
    with pytest.raises(ValueError, match="Exposure time for none not found"):
        _run("da_nodark")
    with pytest.raises(ValueError, match="do not match"):
        _run("da_few")


def test_the_dark_time_comes_before_the_exposure_time(folder):
    with fits.open("a1.fits", mode="update") as hdul:
        hdul[0].header["DARKTIME"] = 120.0
    task = get_task("darksub")
    row = task.run(input="a1", output="t", darkimage="dark").data["values"][0]
    assert row["scale"] == pytest.approx(0.2)
    row = task.run(input="a1", output="t", darkimage="dark",
                   exposure="exptime").data["values"][0]
    assert row["scale"] == pytest.approx(0.1)


def test_a_bias_left_in_one_of_the_two(folder):
    with fits.open("a1.fits", mode="update") as hdul:
        hdul[0].header["ZEROCOR"] = "done"
    result = get_task("darksub").run(input="a1", output="t", darkimage="dark")
    assert "a1 had its bias subtracted and dark did not" in str(result.warnings[0])
