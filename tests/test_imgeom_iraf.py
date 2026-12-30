"""blkavg, blkrep, magnify, shiftlines, rotate and imlintran against IRAF 2.18.

tests/data/iraf_imgeom holds what IRAF wrote (sessions.npz, headers.json) in the 103
sessions of imgeom_cases.py: every pixel type, a line, a cube, every interpolant enlarging,
reducing and shifting each way, every boundary. The pixels are the same to the bit, with
--pixtype '' where IRAF's integers are cut, and so is the world system.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import imgeom, mef
from harwood.core.registry import get_task

DATA = Path(__file__).parent / "data" / "iraf_imgeom"
sys.path.insert(0, str(DATA))

import imgeom_inputs  # noqa: E402
from imgeom_cases import CASES  # noqa: E402

GOLD = np.load(DATA / "sessions.npz")
HEADERS = json.loads((DATA / "headers.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    folder = tmp_path_factory.mktemp("imgeom")
    imgeom_inputs.write(folder)
    return folder


@pytest.fixture
def here(work, monkeypatch):
    monkeypatch.chdir(work)
    return work


def pixels(path):
    with fits.open(path, memmap=False) as hdus:
        hdu = next(h for h in hdus if h.data is not None)
        return np.asarray(hdu.data), mef.load(path)[1]


#: IRAF writes the sums that do not fit in 16 bits wrapped round; harwood stops.
WRAPPED = "a_ushort_sum"


def test_iraf_s_wrapped_sums_are_refused_and_the_rest_agree(here):
    given = dict(input="ushort.fits", b1=3, b2=4, option="sum")
    with pytest.raises(ValueError, match="do not fit"):
        get_task("blkavg").run(**given, output="h_wrapped.fits", pixtype="")
    get_task("blkavg").run(**given, output="h_sum.fits")
    out = pixels("h_sum.fits")[0].astype(np.int64)
    fits_in = out <= 65535
    assert 0 < np.count_nonzero(~fits_in) < 20
    assert np.array_equal(out[fits_in], GOLD[WRAPPED][fits_in])
    assert np.array_equal(out % 65536, GOLD[WRAPPED])


@pytest.mark.parametrize("name", [n for n in CASES if n != WRAPPED])
def test_pixels_and_world_system_are_iraf_s(here, name):
    task, image, given = CASES[name]
    more = {} if task == "blkrep" else {"pixtype": ""}
    more |= {"format": "iraf"} if task not in ("rotate", "imlintran") else {}
    source = f"{image}.fits"
    get_task(task).run(input=[source] if task in ("rotate", "imlintran") else source,
                       output=f"h_{name}.fits", **given, **more)
    out, header = pixels(f"h_{name}.fits")
    assert out.shape == GOLD[name].shape
    assert out.dtype.newbyteorder("=") == GOLD[name].dtype.newbyteorder("=")
    assert np.array_equal(out, GOLD[name])
    for key, value in HEADERS[name].items():
        if key == "BITPIX":
            continue
        if isinstance(value, float):
            assert header[key] == pytest.approx(value, rel=1e-13, abs=1e-15), key
        else:
            assert header[key] == value, key


def test_the_mean_of_integers_keeps_its_fraction(here, tmp_path):
    get_task("blkavg").run(input="ushort.fits", output=str(tmp_path / "a.fits"), b1=3, b2=4)
    out, _ = pixels(tmp_path / "a.fits")
    data = fits.getdata("ushort.fits").astype(float)
    assert out.dtype.kind == "f"
    assert out[0, 0] == pytest.approx(data[:4, :3].mean())
    assert out[-1, -1] == pytest.approx(data[28:, 42:].mean())
    # IRAF cuts it to a whole number: half a count low, about, and never high.
    low = out - GOLD["a_ushort_average"]
    assert low.min() >= 0 and low.max() < 1 and low.mean() > 0.4


def test_a_sum_that_does_not_fit_is_not_written_wrong(here, tmp_path):
    big = np.full((8, 8), 30000, dtype="i2")
    fits.writeto(tmp_path / "big.fits", big)
    source = str(tmp_path / "big.fits")
    get_task("blkavg").run(input=source, output=str(tmp_path / "s.fits"), b1=4, b2=4,
                           option="sum")
    assert (pixels(tmp_path / "s.fits")[0] == 16 * 30000).all()
    with pytest.raises(Exception, match="do not fit"):
        get_task("blkavg").run(input=source, output=str(tmp_path / "t.fits"), b1=4, b2=4,
                               option="sum", pixtype="")


@pytest.fixture
def carried(tmp_path):
    rng = np.random.default_rng(2)
    dq = np.zeros((8, 12), dtype="u1")
    dq[2, 5], dq[3, 4] = 1, 4
    hdu = fits.PrimaryHDU(rng.normal(100, 3, (8, 12)).astype("f4"))
    mef.save(tmp_path / "v.fits", hdu.data, hdu.header, np.full((8, 12), 9.0), dq)
    return tmp_path


def test_the_uncertainty_and_the_flags_go_with_the_blocks(carried):
    run = {"input": str(carried / "v.fits"), "b1": 2, "b2": 2}
    for option, want in (("average", 9.0 / 4), ("sum", 36.0)):
        get_task("blkavg").run(**run, output=str(carried / "o.fits"), option=option)
        _, _, var, dq = mef.load(carried / "o.fits")
        assert np.allclose(var, want)
        assert dq[1, 2] == 5 and np.count_nonzero(dq) == 1
    get_task("blkrep").run(**run, output=str(carried / "r.fits"))
    _, _, var, dq = mef.load(carried / "r.fits")
    assert var.shape == (16, 24) and np.count_nonzero(dq) == 8


def test_a_whole_shift_moves_the_planes_and_a_fraction_says_they_are_lost(carried):
    source = str(carried / "v.fits")
    get_task("shiftlines").run(input=source, output=str(carried / "w.fits"), shift=3)
    _, _, var, dq = mef.load(carried / "w.fits")
    assert var is not None and dq[2, 8] == 1 and dq[3, 7] == 4
    for task, given in (("shiftlines", {"shift": 0.5}), ("magnify", {"xmag": 2}),
                        ("rotate", {"rotation": 10.0})):
        result = get_task(task).run(input=[source] if task == "rotate" else source,
                                    output=str(carried / "x.fits"), **given)
        assert any("neither" in str(w) for w in result.warnings), task


def test_averaging_the_blocks_undoes_the_repeat(here, tmp_path):
    get_task("blkrep").run(input="real.fits", output=str(tmp_path / "r.fits"), b1=2, b2=4)
    get_task("blkavg").run(input=str(tmp_path / "r.fits"), output=str(tmp_path / "b.fits"),
                           b1=2, b2=4)
    out, header = pixels(tmp_path / "b.fits")
    assert np.array_equal(out, fits.getdata("real.fits"))
    assert header["CRPIX1"] == pytest.approx(12.25)
    assert header["CD2_2"] == pytest.approx(1.5e-4)


def test_the_sky_stays_where_it_was(here, tmp_path):
    from astropy.wcs import WCS

    before = WCS(fits.getheader("real.fits")).wcs_pix2world([[11.3, 8.6]], 0)[0]
    for task, given in (("blkavg", dict(b1=3, b2=2)), ("magnify", dict(xmag=2.0, x1=4.0)),
                        ("rotate", dict(rotation=30.0, ncols=0, nlines=0)),
                        ("shiftlines", dict(shift=2.5))):
        path = tmp_path / f"{task}.fits"
        get_task(task).run(input=["real.fits"] if task == "rotate" else "real.fits",
                           output=str(path), **given)
        out, header = pixels(path)
        x, y = WCS(header, naxis=2).wcs_world2pix([before], 0)[0]
        yy, xx = np.mgrid[:out.shape[0], :out.shape[1]]
        near = (np.hypot(xx - x, yy - y) < (12 if task == "magnify" else 6))
        light = np.where(near, out - np.median(out), 0).clip(0)
        light[light < 0.2 * light.max()] = 0
        assert (light * xx).sum() / light.sum() == pytest.approx(x, abs=0.35), task
        assert (light * yy).sum() / light.sum() == pytest.approx(y, abs=0.35), task


def test_magnify_says_what_iraf_says(here, tmp_path):
    given = dict(input="real.fits", output=str(tmp_path / "m.fits"), xmag=2.3, ymag=1.7,
                 logfile=str(tmp_path / "log"))
    get_task("magnify").run(**given)
    said = (tmp_path / "log").read_text(encoding="utf-8").splitlines()
    assert said[3:] == ["  Interpolation is linear.", "  Boundary extension is nearest.",
                        "  Output coordinates in terms of input coordinates:",
                        "    x1 =         1., x2 =        43., dx =   0.434783",
                        "    y1 =         1., y2 =        31., dy =   0.588235"]


@pytest.mark.parametrize("task, given, words", [
    ("magnify", {}, "no magnification"), ("magnify", {"xmag": 0}, "no image"),
    ("magnify", {"xmag": 2, "x1": 9, "x2": 3}, "ends before"),
    ("magnify", {"xmag": 2, "interpolation": "cubic"}, "not an interpolant"),
    ("shiftlines", {"shift": 44}, "leaves nothing")])
def test_what_cannot_be_done_is_said(here, tmp_path, task, given, words):
    with pytest.raises(Exception, match=words):
        get_task(task).run(input="real.fits", output=str(tmp_path / "n.fits"), **given)


def test_whole_is_iraf_s_fp_equalr():
    assert imgeom.whole(3.0) and imgeom.whole(-2) and not imgeom.whole(2.001)
