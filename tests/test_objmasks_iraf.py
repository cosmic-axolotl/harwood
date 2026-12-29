"""objmasks, findthresh, skysep and skygroup against IRAF 2.18's: the masks and the maps of the
sky pixel for pixel, and what they print.

tests/data/iraf_objmasks holds the images (om_inputs.py), the cases (om_cases.py) and IRAF's
answers (run.py -> objmasks.json). Where IRAF is wrong the fixture `iraf_s` puts its mistakes
back, and tests of their own say what the right answer is."""

from __future__ import annotations

import base64
import importlib.util
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from click.testing import CliRunner

from harwood.core import images, objmasks, plio, skygroup
from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_objmasks"
GOLD = json.loads((HERE / "objmasks.json").read_text(encoding="utf-8"))
f32 = np.float32


def _load(name: str, where: Path = HERE):
    spec = importlib.util.spec_from_file_location(f"objmasks_{name}", where / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cases, inputs = _load("om_cases"), _load("om_inputs")
near = _load("near", Path(__file__).parent)

#: IRAF writes no mask for these, and harwood does or says why not.
WITHOUT = {"om_refused", "om_small", "om_tall"}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    where = tmp_path_factory.mktemp("objmasks")
    inputs.write(where)
    return where


@pytest.fixture
def folder(made, tmp_path, monkeypatch):
    for path in made.iterdir():
        (tmp_path / path.name).write_bytes(path.read_bytes())
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _irafs_weights(k):
    """convolve.x: the multiples of the first line are taken for it before the weights are
    added, and the noise is lowered by the root of their sum."""
    rows, scales = k.copy(), np.ones(len(k), f32)
    for i in range(1, len(k)):
        if (k[i] != 0).all() and (k[0] != 0).all():
            ratio = k[i] / k[0]
            if np.allclose(ratio, ratio[0], rtol=1e-6):
                rows[i], scales[i] = k[0], ratio[0]
    total = f32(rows.sum())
    return (rows / total * scales[:, None]).astype(f32), f32(np.sqrt(total))


@pytest.fixture
def iraf_s(monkeypatch):
    """mapio.x:120 (b over the whole sample at the image's end), detect.x:523 (merge only
    after a pixel at the left), grow.x (the fluxes that newobj cleared), convolve.x."""
    monkeypatch.setattr(objmasks, "_fraction", lambda line, a, b: (line - a) / 5)
    monkeypatch.setattr(objmasks, "_joins", lambda: False)
    monkeypatch.setattr(objmasks, "_rivals", np.zeros_like)
    monkeypatch.setattr(objmasks, "_noise", lambda k, whole: False)
    monkeypatch.setattr(objmasks, "_weights", _irafs_weights)


def _unpack(packed, kind):
    shape, text = packed
    return np.frombuffer(zlib.decompress(base64.b64decode(text)), kind).reshape(shape)


def _run(case: str, **more):
    task, params = cases.CASES[case]
    return get_task(task).run(**(params | more))


def _said(result) -> list[str]:
    """What IRAF prints: the kernel goes to its standard error, and it takes .fits off."""
    out, skip = [], False
    for line in result.data["text"]:
        if line == "    Convolution:":
            skip = True
        elif not (skip and line.startswith("      ")):
            skip = False
            out.append(line.replace(".fits - ", " - "))
    return out


def _map_is(name: str, gold: dict, case: str) -> None:
    kind = {"sky": "sky", "sig": "sig"}[name]
    with fits.open(f"{name}.fits") as hdul:
        ours, header = hdul[0].data, hdul[0].header
        assert header["BITPIX"] == -32
    theirs = _unpack(gold[kind], ">f4")
    if sys.platform == "win32":
        np.testing.assert_allclose(ours, theirs, rtol=1e-6, err_msg=case)
    else:
        np.testing.assert_array_equal(ours, theirs, err_msg=case)
    for key, value in gold[f"{kind}_wcs"].items():
        assert float(header[key]) == pytest.approx(value, rel=1e-7), (case, key)


@pytest.mark.parametrize("case",
                         [c for c in GOLD if c.startswith("om_") and c not in WITHOUT])
def test_objmasks_as_iraf(folder, iraf_s, case):
    result = _run(case)
    gold = GOLD[case]
    near.same(_said(result), gold["out"], case)
    np.testing.assert_array_equal(plio.read("om.pl")[0], _unpack(gold["om"], ">i4"),
                                  err_msg=case)
    for name in ("sky", "sig"):
        assert Path(f"{name}.fits").exists() == (name in gold)
        if name in gold:
            _map_is(name, gold, case)


@pytest.mark.parametrize("case", [c for c in GOLD if c.startswith("th_")])
def test_findthresh_as_iraf(folder, case):
    ours, theirs = ([" ".join(line.split()) for line in text if line.strip()]
                    for text in (_run(case).data["text"], GOLD[case]["out"]))
    near.same(ours, theirs, case)


@pytest.mark.parametrize("case", [c for c in GOLD if c.startswith("sep_")])
def test_skysep_as_iraf(case):
    ours = _run(case, verbose=True).data["text"]
    # PyRAF's printf fills the hours with a blank.
    near.same([line.replace("( ", "(").replace(",  ", ", ") for line in ours],
              [line.replace("( ", "(").replace(",  ", ", ") for line in GOLD[case]["out"]])


def _grouped(files: dict, extn: str = "") -> list:
    return sorted(sorted(" ".join(line.split()) for line in lines)
                  for name, lines in files.items() if name != f"g{extn}")


def _groups(extn: str = "") -> dict:
    return {p.name: p.read_text(encoding="utf-8").splitlines()
            for p in Path().glob(f"g_*{extn}")} | {
        f"g{extn}": Path(f"g{extn}").read_text(encoding="utf-8").splitlines()}


@pytest.mark.parametrize("case", ["gr_apart", "gr_keep", "gr_extn", "gr_deg", "gr_sep"])
def test_skygroup_as_iraf(folder, case):
    """The same groups. IRAF's sort does not keep the order inside them."""
    _run(case)
    extn = cases.CASES[case][1].get("extn", "")
    ours, gold = _groups(extn), GOLD[case]["files"]
    assert set(ours) == set(gold)
    assert ours[f"g{extn}"] == gold[f"g{extn}"]
    assert _grouped(ours, extn) == _grouped(gold, extn)


# ---------------------------------------------------------- where IRAF is wrong

def test_a_group_at_the_two_sides_of_0h(folder):
    """IRAF makes two of it, with two of the three in both."""
    assert len(GOLD["gr_zero"]["files"]) == 4
    _run("gr_zero", keepcoords=False)
    assert _groups() == {"g": ["g_001", "g_002"], "g_001": ["c", "e"],
                         "g_002": ["b", "a", "d"]}


def test_rows_of_fields_that_alternate(folder):
    """Eight groups of one field each, in IRAF: two rows of four."""
    assert len(GOLD["gr_rows"]["files"]) == 9
    _run("gr_rows", keepcoords=False)
    files = _groups()
    assert [len(files[name]) for name in files["g"]] == [4, 4]
    assert files["g_002"] == ["f1.fits", "f3.fits", "f5.fits", "f7.fits"]


def test_groups_are_links_of_a_chain():
    rng = np.random.default_rng(8)
    ra, dec = rng.uniform(0, 360, 400), np.degrees(np.arcsin(rng.uniform(-1, 1, 400)))
    found = skygroup.groups(ra, dec, 5 * 3600)
    assert sorted(i for g in found for i in g) == list(range(400))
    where = {i: k for k, g in enumerate(found) for i in g}
    for i in range(400):
        near_i = [j for j in range(400) if j != i and skygroup.separation(
            ra[i], dec[i], ra[j], dec[j]) <= 5 * 3600]
        assert all(where[j] == where[i] for j in near_i)
        assert near_i or len(found[where[i]]) == 1


@pytest.mark.parametrize("case", ["om_bilinear", "om_gauss"])
def test_a_kernel_that_is_not_flat(folder, case):
    """All the image is one object in IRAF, because the weights do not add up to one."""
    assert (_unpack(GOLD[case]["om"], ">i4") == objmasks.FIRST).all()
    row = _run(case).data["rows"][0]
    assert 60 < row["objects"] < 75
    assert row["masked"] < 25


@pytest.mark.parametrize("text", ["", "block 3 3", "bilinear 3 3", "gauss 5 5 1 1",
                                  "1 2 1, 2 3 2, 1 2 1", "4 4 4, 4 4 4, 4 4 4"])
def test_the_noise_after_the_convolution(text):
    """Three sigma are 0.135% of the sky, whatever the kernel, also next to bad pixels."""
    data = np.random.default_rng(1).normal(0, 1, (700, 700)).astype(f32)
    bad = np.zeros(data.shape, np.int32)
    bad[:, ::4] = 1
    smooth, weight = objmasks.convolved(data, None, text)
    assert (smooth * weight).std() == pytest.approx(1, abs=0.01)
    smooth, weight = objmasks.convolved(data, bad, text)
    assert (smooth * weight)[bad == 0].std() == pytest.approx(1, abs=0.01)


def test_the_kernels():
    k = objmasks.kernel("bilinear 5 3")
    assert k.tolist() == [[1, 2, 3, 2, 1], [2, 4, 6, 4, 2], [1, 2, 3, 2, 1]]
    assert objmasks.kernel("gauss 3 3 1 1")[1].tolist() == pytest.approx([0.60653, 1, 0.60653],
                                                                         abs=1e-5)
    for text in ("block 2 3", "cone 3 3", "1 2, 1 2 3", "block 3", "0 0 0", "a b"):
        with pytest.raises(ValueError):
            objmasks.kernel(text)


def _objects(state, value=None, eight=True):
    data = np.where(np.array(state) > 0, 100.0, 0.0) if value is None \
        else np.array(value, float)
    s = objmasks.Settings(convolve="", minpix=1, neighbors=8 if eight else 4)
    flat = np.zeros(data.shape, f32)
    return objmasks.detect(data.astype(f32), flat, flat + 1, None, s)


def test_two_arms_that_meet_at_a_point(monkeypatch):
    """Joined by the corners of the pixel below: one object, and two in IRAF."""
    vee = [[1, 0, 0, 0, 1], [0, 1, 0, 1, 0], [0, 0, 1, 0, 0]]
    assert len(_objects(vee)) == 1
    assert len(_objects(vee, eight=False)) == 5
    monkeypatch.setattr(objmasks, "_joins", lambda: False)
    assert len(_objects(vee)) == 2


def test_the_labels_are_those_of_a_flood():
    """Any pattern, against a flood fill."""
    rng = np.random.default_rng(4)
    for eight in (True, False):
        state = rng.random((60, 70)) < (0.38 if eight else 0.55)
        found = _objects(state, eight=eight)
        seen, count = np.zeros(state.shape, int), 0
        for y, x in np.argwhere(state):
            if seen[y, x]:
                continue
            count += 1
            stack = [(y, x)]
            while stack:
                j, i = stack.pop()
                if not (0 <= j < 60 and 0 <= i < 70) or not state[j, i] or seen[j, i]:
                    continue
                seen[j, i] = count
                stack += [(j + a, i + b) for a in (-1, 0, 1) for b in (-1, 0, 1)
                          if eight or abs(a) + abs(b) == 1]
        assert len(found) == count
        pairs = set(zip(seen[state].tolist(), found.labels[state].tolist(), strict=True))
        assert len(pairs) == count


def test_a_pixel_between_two_goes_to_the_brighter(monkeypatch):
    value = [[0] * 5, [50, 0, 900, 0, 0], [0] * 5]
    found = _objects(None, value)
    free = np.zeros((3, 5), bool)
    assert objmasks.grow(found, free, 1, 99)[1].tolist() == [1, 2, 2, 2, 0]
    monkeypatch.setattr(objmasks, "_rivals", np.zeros_like)
    assert objmasks.grow(found, free, 1, 99)[1].tolist() == [1, 1, 2, 2, 0]


def test_the_last_lines_of_a_map():
    """A plane sampled every five lines is still a plane at the end."""
    out = objmasks.sampled(lambda line: np.full(3, line, f32), 13, 3)
    np.testing.assert_allclose(out[:, 0], np.arange(1, 14), rtol=1e-6)


# ------------------------------------------------------------ what IRAF refuses

def test_a_small_image(folder):
    """IRAF: Fitting error. Its margin of 50 lines leaves none of 80."""
    assert "Fitting error" in " ".join(GOLD["om_small"]["err"])
    row = _run("om_small").data["rows"][0]
    assert row["objects"] > 3 and row["masked"] < 40


def test_an_image_one_block_wide(folder, iraf_s):
    """IRAF opens the map as map[1:1,1:3], which loses the axis, and reads it along x: three
    objects, no second map and no mask."""
    gold = GOLD["om_tall"]
    assert "om" not in gold and "    3 objects detected" in gold["out"]
    result = _run("om_tall", updatesky=False)
    for name in ("sky", "sig"):
        _map_is(name, gold, name)
    assert 20 < result.data["rows"][0]["objects"] < 40


def test_no_sky_left_the_second_time(folder, monkeypatch):
    measure, calls = objmasks.Blocks.measure, []

    def once(self, *args):
        calls.append(1)
        return measure(self, *args) if len(calls) == 1 else None

    monkeypatch.setattr(objmasks.Blocks, "measure", once)
    result = _run("om_plain")
    assert any("the maps are the first ones" in str(w) for w in result.warnings)
    first = fits.getdata("sky.fits")
    monkeypatch.setattr(objmasks.Blocks, "measure", measure)
    _run("om_plain", updatesky=False, skys="sky2", sigmas="sig2")
    np.testing.assert_array_equal(first, fits.getdata("sky2.fits"))


def test_no_sky_at_all(folder):
    with pytest.raises(ValueError, match="no block of the image has enough sky"):
        _run("om_refused")


# ------------------------------------------------------------------- harwood's

def test_an_extension_for_each(folder):
    stars, small = (fits.getdata(f"{n}.fits") for n in ("stars", "wide"))
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(stars, name="im1"),
                  fits.ImageHDU(small, name="im2"),
                  fits.ImageHDU(stars, name="other")]).writeto("mosaic.fits")
    result = get_task("objmasks").run(images="mosaic.fits", objmasks="mm", skys="ss",
                                      extnames="im[1-2]", record=True)
    with fits.open("mm.fits") as hdul, fits.open("ss.fits") as skies:
        assert [h.name for h in hdul[1:]] == ["IM1", "IM2"] == [h.name for h in skies[1:]]
        assert hdul[1].data.shape == stars.shape and hdul[2].data.shape == small.shape
        first = hdul[1].data.copy()
        skies = [h.data.copy() for h in skies[1:]]
    assert [Path(p).name for p in result.outputs] == ["mm.fits", "ss.fits"]
    assert fits.getheader("mosaic.fits", "im2")["OBJMASK"] == "mm.fits[IM2]"
    assert "OBJMASK" not in fits.getheader("mosaic.fits", "other")
    _run("om_plain")
    np.testing.assert_array_equal(first, plio.read("om.pl")[0])
    np.testing.assert_array_equal(skies[0], fits.getdata("sky.fits"))
    # The maps go back in by extension, and the mask as a bad pixel mask.
    again = get_task("objmasks").run(images="mosaic.fits", objmasks="again.fits", skys="ss",
                                     extnames="im1", masks="mm.fits")
    assert "Use input sky: ss" in "\n".join(again.data["text"])
    with fits.open("again.fits") as hdul:
        assert hdul[1].data[first >= 11].min() >= 10
    with pytest.raises(ValueError, match="holds one mask"):
        get_task("objmasks").run(images="mosaic.fits", objmasks="mm.pl")


def test_dq_is_a_bad_pixel_mask_but_a_saturated_star_is_a_star(folder):
    from harwood.core import dq

    stars = fits.getdata("stars.fits").copy()
    quality = np.zeros(stars.shape, np.uint16)
    quality[:, 10] = dq.BAD_PIXEL
    y, x = np.unravel_index(stars[20:-20, 20:-20].argmax(), (220, 260))
    quality[y + 20, x + 20] = dq.SATURATED
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(stars, name="SCI"),
                  fits.ImageHDU(quality, name="DQ")]).writeto("dq.fits")
    get_task("objmasks").run(images="dq.fits", objmasks="om.fits")
    mask = fits.getdata("om.fits")
    assert mask.shape == stars.shape
    assert (mask[:, 10] == 1).all()
    assert mask[y + 20, x + 20] >= objmasks.FIRST


def test_nan_is_bad(folder):
    with fits.open("stars.fits", mode="update") as hdul:
        hdul[0].data[100:110, 100:110] = np.nan
    get_task("objmasks").run(images="stars.fits", objmasks="om")
    assert (plio.read("om.pl")[0][100:110, 100:110] == 1).all()


def test_what_it_does_not_accept(folder):
    task = get_task("objmasks")
    for message, more in {
            "nothing to look for": dict(hdetect=False), "is no size": dict(blksize=0),
            "Unrecognized convolution": dict(convolve="cone 3 3"),
            "Can't open map": dict(exps="nothing"),
            "written over": dict(objmasks="stars.fits")}.items():
        with pytest.raises(ValueError, match=message):
            task.run(images="stars.fits", **({"objmasks": "om"} | more))
    with pytest.raises(ValueError, match="once for each image"):
        task.run(images="stars.fits,wide.fits", objmasks="a,b", skys="sky")
    with pytest.raises(ValueError, match="2 image\\(s\\) and 1 object masks"):
        task.run(images="stars.fits,wide.fits", objmasks="a")
    assert not Path("om.pl").exists()


def test_the_image_is_left_alone(folder):
    before = Path("stars.fits").read_bytes()
    _run("om_plain")
    assert Path("stars.fits").read_bytes() == before


def test_a_map_goes_back_in(folder):
    """A second run takes the maps of the first as they are."""
    _run("om_plain")
    data, header = images.read("sky.fits")
    assert header["OBJECT"] == "Sky for stars.fits" or "Sky for" in header["OBJECT"]
    result = _run("om_plain", objmasks="om2")
    assert "    Use input sky: sky" in result.data["text"]
    np.testing.assert_array_equal(images.read("sky.fits")[0], data)


def test_findthresh_reads_the_header(folder):
    with fits.open("stars.fits", mode="update") as hdul:
        hdul[0].header["GAIN"], hdul[0].header["RN"] = 2.3, 13.0
    task = get_task("findthresh")
    row = task.run(images="stars.fits", readnoise="RN").data["values"][0]
    given = task.run(images="stars.fits", gain=2.3, readnoise=13).data["values"][0]
    assert row == given
    for more, message in ((dict(data=100), "--gain not given"),
                          (dict(images="stars.fits", gain="NOPE"), "nor a keyword"),
                          (dict(gain=1, readnoise=1), "no level and no image"),
                          (dict(data=-500, gain=2, readnoise=3), "has no noise")):
        with pytest.raises(ValueError, match=message):
            task.run(**more)


def test_skygroup_refuses(folder):
    task = get_task("skygroup")
    for text, message in {"25 10 a\n": "not on the sky", "1\n": "no declination",
                          "one 10 a\n": "cannot read", "# only\n": "No data"}.items():
        Path("bad.txt").write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            task.run(input="bad.txt", output="g")
    task.run(input="apart.txt", output="g")
    with pytest.raises(ValueError, match="already exist"):
        task.run(input="zero.txt", output="g")


def test_a_negative_declination_on_the_command_line():
    from harwood.cli.main import app

    words = ["skysep", "5.5", "-69.75", "5.51", "-69:42:00", "--verbose"]
    run = CliRunner().invoke(app, words)
    assert run.exit_code == 0 and "259.64 arcsec" in run.output
    run = CliRunner().invoke(app, ["skysep", "5.5", "-69.75", "5.51", "-69:42", "--verbos"])
    assert run.exit_code != 0 and "--verbos" in run.output
