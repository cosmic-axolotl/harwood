"""longslit's extinction, fluxcalib, fceval and lscombine against IRAF 2.18's, pixel for pixel.

tests/data/iraf_longslit2 holds the images (l2_inputs.py), the cases (l2_cases.py) and IRAF's
answers (run.py -> longslit2.json). Where IRAF is wrong the test puts its mistake back, and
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

from harwood.core import dq, gsurfit, lscombine
from harwood.core.asttools import airmassx
from harwood.core.obstime import hours
from harwood.core.registry import get_task
from harwood.tasks import lscalib
from harwood.tasks import lscombine as task_lscombine

HERE = Path(__file__).parent / "data" / "iraf_longslit2"
GOLD = json.loads((HERE / "longslit2.json").read_text(encoding="utf-8"))
f32 = np.float32


def _load(name: str, where: Path = HERE):
    spec = importlib.util.spec_from_file_location(f"longslit2_{name}", where / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load("l2_cases").CASES


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    where = tmp_path_factory.mktemp("fresh")
    _load("l2_inputs").write(where)
    return where


@pytest.fixture
def folder(made, tmp_path, monkeypatch):
    import shutil

    shutil.copytree(made, tmp_path, dirs_exist_ok=True)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run(case: str, **more):
    task, params = CASES[case]
    params = dict(params)
    if task == "lscombine":
        params["input"] = params["input"].split(",")
        params["exposure_key"] = params.pop("expname", "")
        params.setdefault("masktype", "none")
    if task == "fluxcalib":
        params.setdefault("exposure", "otime")
    if task != "fceval":
        params["format"] = "iraf"
    return get_task(task).run(**(params | more))


def _pixels(image: dict) -> np.ndarray:
    kind = {16: ">i2", 32: ">i4", -32: ">f4"}[image["bitpix"]]
    return np.frombuffer(zlib.decompress(base64.b64decode(image["data"])),
                         kind).reshape(image["shape"])


def _gold(case: str, name: str = "o.fits") -> np.ndarray:
    return _pixels(GOLD[case]["images"][name])


def _ours(name: str = "o.fits"):
    with fits.open(name) as hdul:
        hdu = next(h for h in hdul if h.data is not None)
        header = hdul[0].header.copy()
        if hdu is not hdul[0]:
            header.extend(hdu.header, update=True)
        return np.array(hdu.data), header


def _same(case: str, name: str = "o.fits") -> None:
    """Every bit of lscombine's; of the factors, which are powers of ten, the last one may be
    another on another processor."""
    rtol = 0.0 if case.startswith("ls_") else 3e-7
    ours, header = _ours(name)
    theirs = _gold(case, name)
    assert ours.shape == theirs.shape
    if case in ("ex_cubey", "fl_cube") and name == "o.fits":
        # IRAF takes the last wavelength of a cube along the columns from outside its table
        assert (theirs[:, -1] == 0).all() and (ours[:, -1] > 0).all()
        ours, theirs = ours[:, :-1], theirs[:, :-1]
    np.testing.assert_allclose(ours.astype(float), theirs.astype(float), rtol=rtol,
                               err_msg=f"{case} {name}")
    for key, value in GOLD[case]["images"][name]["cards"].items():
        if key in ("CD1_1", "CD2_2") and key not in header:
            assert value == 1.0                 # IRAF fills in the other axis' step
        elif isinstance(value, float):
            assert float(header[key]) == pytest.approx(value, rel=1e-6), key
        elif key != "OBJECT":
            assert header[key] == value, key


# -------------------------------------------------------------- extinction

ODD = {"ex_short", "ex_nodc", "ex_nosky", "ex_done", "ex_few", "ex_two", "ex_inplace",
       "ex_sky", "ex_ha", "ex_st"}


@pytest.mark.parametrize("case", [c for c in CASES if c.startswith("ex_") and c not in ODD])
def test_extinction_as_iraf(folder, case):
    result = _run(case)
    assert result.data["text"] == GOLD[case]["out"]
    _same(case)


@pytest.mark.parametrize("case,name", [("ex_inplace", "spx.fits"), ("ex_sky", "st.fits")])
def test_extinction_over_the_input(folder, case, name):
    _run(case)
    _same(case, name)


@pytest.mark.parametrize("case", ["ex_ha", "ex_st"])
def test_the_airmass_worked_out_is_written(folder, case):
    """IRAF writes it in the input it opened to read, and it is lost."""
    _run(case)
    _same(case)
    assert "AIRMASS" not in GOLD[case]["images"]["o.fits"]["cards"]

    ha = hours("2:41:07.5") if case == "ex_ha" else hours("3:02:55.7") - hours("5:13:42.1")
    assert _ours()[1]["AIRMASS"] == pytest.approx(
        airmassx(ha, hours("-29:15:12"), hours("-30:10:06")), rel=1e-5)


def test_extinction_of_whole_counts(folder):
    """IRAF writes a 16-bit image back in 16 bits, its fractions dropped."""
    _run("ex_short")
    ours, _ = _ours()
    assert ours.dtype.kind == "f"
    np.testing.assert_allclose(np.trunc(ours), _gold("ex_short"), atol=1)
    assert (np.trunc(ours) != _gold("ex_short")).mean() < 0.01


@pytest.mark.parametrize("case", ["ex_nodc", "ex_nosky", "ex_done"])
def test_nothing_is_written_of_an_image_left_out(folder, case):
    """IRAF leaves an image of one pixel, with the header of the input."""
    assert GOLD[case]["images"]["o.fits"]["shape"] == [1]
    result = _run(case)
    assert not Path("o.fits").exists() and not result.outputs
    assert len(result.warnings) == 1 and result.warnings[0].fix


def test_the_others_are_still_corrected(folder):
    result = _run("ex_two")
    _same("ex_two")
    _same("ex_two", "q.fits")
    assert not Path("p.fits").exists() and "nodc" in str(result.warnings[0])


def test_an_output_for_each_input(folder):
    with pytest.raises(ValueError):
        _run("ex_few")


def test_extinction_carries_the_variance(folder):
    data, header = _ours("spx.fits")
    var, flags = np.full(data.shape, 4.0, f32), np.zeros(data.shape, np.uint16)
    flags[3, 4] = dq.COSMIC_RAY
    fits.HDUList([fits.PrimaryHDU(header=header), fits.ImageHDU(data, name="SCI"),
                  fits.ImageHDU(var, name="VAR"),
                  fits.ImageHDU(flags, name="DQ")]).writeto("mef.fits")
    get_task("extinction").run(input="mef", output="o", extinction="ext.dat")
    with fits.open("o.fits") as hdul:
        by = hdul["SCI"].data / data
        np.testing.assert_allclose(hdul["VAR"].data, 4 * by ** 2, rtol=1e-5)
        assert hdul["DQ"].data[3, 4] == dq.COSMIC_RAY
    with pytest.raises(AssertionError):         # twice does nothing
        assert get_task("extinction").run(input="o", output="p").outputs


def test_extinction_warns_beyond_its_table(folder):
    Path("few.dat").write_text("4400 .24\n4800 .18\n5000 .15\n5100 .14\n", encoding="utf-8")
    result = _run("ex_x", extinction="few.dat")
    assert any("outside the extinction table" in str(w) for w in result.warnings)


# --------------------------------------------------------------- fluxcalib

ODD = {"fl_red", "fl_inplace", "fl_two", "fl_notime", "fl_zero", "fl_done", "fl_lost"}


@pytest.mark.parametrize("case", [c for c in CASES if c.startswith("fl_") and c not in ODD])
def test_fluxcalib_as_iraf(folder, case):
    result = _run(case)
    assert result.data["text"] == GOLD[case]["out"]
    _same(case)
    beyond = any("beyond the sensitivity" in str(w) for w in result.warnings)
    assert beyond == (case in ("fl_beyond", "fl_edge"))
    raw = CASES[case][1]["input"]
    np.testing.assert_array_equal(_ours(f"{raw}.fits")[0],
                                  _gold(case, f"{raw}.fits"))


def test_fluxcalib_of_several_and_in_place(folder):
    _run("fl_two")
    for name in ("o", "p", "q"):
        _same("fl_two", f"{name}.fits")
    _run("fl_inplace")
    _same("fl_inplace", "spx.fits")


def test_a_frame_that_runs_to_the_blue(folder, monkeypatch):
    """IRAF's flux is negative when the wavelengths fall along the axis."""
    assert _gold("fl_red").min() < 0
    _run("fl_red")
    np.testing.assert_allclose(_ours()[0], -_gold("fl_red"), rtol=3e-7)
    monkeypatch.setattr(lscalib, "_width", lambda wpc: wpc)
    _run("fl_red")
    _same("fl_red")


@pytest.mark.parametrize("case", ["fl_notime", "fl_zero", "fl_done"])
def test_fluxcalib_without_a_time(folder, case):
    result = _run(case)
    assert not result.outputs and not Path("o.fits").exists()
    assert len(result.warnings) == 1 and result.warnings[0].fix


def test_the_input_is_not_lost(folder):
    """IRAF deletes the output when it fails, which in place is the only copy."""
    assert GOLD["fl_lost"]["gone"] == ["notime.fits"]
    before = Path("notime.fits").read_bytes()
    _run("fl_lost")
    assert Path("notime.fits").read_bytes() == before


def test_the_time_is_found(folder):
    _run("fl_exptime", exposure="")
    _same("fl_exptime")


# ------------------------------------------------------------------ fceval

def _table(lines) -> np.ndarray:
    return np.array([[float(v) for v in line.split()] for line in lines])


@pytest.mark.parametrize("case", ["fc_wave", "fc_slit", "fc_both", "fc_stdout"])
def test_fceval_as_iraf(folder, case):
    result = _run(case)
    lines = result.data["text"] if case == "fc_stdout" else \
        Path("o.txt").read_text(encoding="utf-8").splitlines()
    np.testing.assert_allclose(_table(lines), _table(GOLD[case].get("o") or GOLD[case]["out"]),
                               rtol=3e-15)


def _iraf_evaluate(fits_, points):
    """t_fceval.x's loop: the other fits added as many times as the first axis has, at the y it
    last found, and divided by the axis' own count."""
    out, y = [], [0.0, 0.0]
    for x in points:
        for j, these in enumerate(fits_):
            if not these:
                y[j] = x[j]
                continue
            y[j] = gsurfit.evaluate(these[0], x[0], x[1])
            for i in range(1, len(fits_[0])):
                y[j] += gsurfit.evaluate(these[i], x[0], y[1])
            y[j] /= len(these)
        out.append(tuple(y))
    return out


@pytest.mark.parametrize("case", ["fc_twowave", "fc_slitwave", "fc_twoslit", "fc_four"])
def test_the_average_of_two_fits(folder, case, monkeypatch):
    """IRAF's average of two wavelengths is half of one."""
    _run(case)
    ours = _table(Path("o.txt").read_text(encoding="utf-8").splitlines())
    ones = []
    for name in CASES[case][1]["fitnames"].split(","):
        get_task("fceval").run(input="coords.txt", output="p.txt", fitnames=name)
        ones.append(_table(Path("p.txt").read_text(encoding="utf-8").splitlines()))
    names = CASES[case][1]["fitnames"].split(",")
    for column, these in ((2, ("arct", "arcu")), (3, ("arc", "legarc"))):
        mine = [t[:, column] for n, t in zip(names, ones, strict=True) if n in these]
        if mine:
            np.testing.assert_allclose(ours[:, column], np.mean(mine, axis=0), rtol=1e-14)
    monkeypatch.setattr(lscalib, "_evaluate", _iraf_evaluate)
    _run(case)
    ours = _table(Path("o.txt").read_text(encoding="utf-8").splitlines())
    # with two slit fits, IRAF's first y is whatever its memory held
    skip = 1 if case in ("fc_twoslit", "fc_four") else 0
    np.testing.assert_allclose(ours[skip:], _table(GOLD[case]["o"])[skip:], rtol=1e-12)


def test_fceval_without_the_fit(folder):
    with pytest.raises(ValueError, match="Cannot open database"):
        _run("fc_missing")


def test_fceval_warns_off_the_frame(folder):
    Path("far.txt").write_text("10 900\n", encoding="utf-8")
    result = _run("fc_wave", input="far.txt")
    assert any("outside the part of the frame" in str(w) for w in result.warnings)


# --------------------------------------------------------------- lscombine

ODD = {"ls_twelve", "ls_twelvefree", "ls_short", "ls_somemask", "ls_lastmask"}


def _log(lines, masks: bool = True) -> list[str]:
    """The log without its date, the threshold IRAF sets itself, and the names of the
    temporary masks."""
    out = [re.sub(r"^\w{3} [ \d]\d [ \d]\d:\d\d: ", "", line) for line in lines
           if "lthreshold = -9.89" not in line]
    out = [re.sub(r" (mlsc\w+\.pl|bpm\d\.fits)$", " MASK", line) for line in out]
    return [re.sub(r"  statsec = .*", "  statsec", line) for line in out]


@pytest.mark.parametrize("case", [c for c in CASES if c.startswith("ls_") and c not in ODD])
def test_lscombine_as_iraf(folder, case):
    result = _run(case)
    _same(case)
    assert _log(result.data["text"]) == _log(GOLD[case]["out"])
    names = [v for k, v in _ours()[1].items() if re.match(r"IMCMB\d+", k)]
    assert [n.removesuffix(".fits") for n in names] == \
        [n.removesuffix(".fits") for n in GOLD[case]["images"]["o.fits"]["imcmb"]]


def test_the_other_images(folder):
    from harwood.core import plio

    _run("ls_outputs")
    for name in ("nrej", "rej", "bpm", "exp"):
        np.testing.assert_array_equal(plio.read(Path(f"{name}.pl"))[0],
                                      _gold("ls_outputs", f"{name}_pl.fits"), err_msg=name)
    np.testing.assert_allclose(_ours("sig.fits")[0], _gold("ls_outputs", "sig.fits"),
                               rtol=1e-6)


def test_a_dozen_frames_in_their_order(folder, monkeypatch):
    """IRAF gives the scale of the third to the eleventh."""
    _run("ls_twelve")
    ours, theirs = _ours()[0], _gold("ls_twelve")
    assert abs(ours / theirs - 1).max() > 0.05
    # each frame is k times the first, and its scale 1 / k: together, the first's level
    first = get_task("lscombine").run(input=["q01"], output="one", logfile="", format="iraf")
    assert first.outputs
    centre = ours[4:12, 5:10].mean() / _ours("one.fits")[0][4:12, 5:10].mean()
    assert abs(centre - 1) < 0.35
    monkeypatch.setattr(task_lscombine, "_order", lambda n: sorted(range(n), key=str))
    for case in ("ls_twelve", "ls_twelvefree"):
        assert _log(_run(case).data["text"]) == _log(GOLD[case]["out"])
        _same(case)


def test_frames_of_whole_counts(folder, monkeypatch):
    """IRAF resamples a 16-bit frame into 16 bits: its fractions go, and where it does not
    reach there are zeros, which are averaged in."""
    result = _run("ls_short")
    ours, theirs = _ours()[0], _gold("ls_short")
    assert result.data["rejected"] > 0 and theirs[0, 0] < 0.4 * ours[0, 0]
    monkeypatch.setattr(task_lscombine, "_kept", lambda data, kind: np.where(
        data == lscombine.OUTSIDE, 0, np.trunc(data)) if kind == "short" else data)
    monkeypatch.setattr(task_lscombine.LsCombine, "_reaches",
                        lambda self, index, frame: np.ones(frame.shape, bool))
    _run("ls_short")
    _same("ls_short")


def test_a_frame_without_a_mask(folder):
    """Where one frame has a mask and the next none, only the mask's pixels are left out."""
    _run("ls_lastmask", nrejmasks="n.fits")
    counts = _ours("n.fits")[0]
    _run("ls_unmasked", input=["m1", "s2", "s3"], nrejmasks="u.fits")
    more = counts - _ours("u.fits")[0]
    assert set(np.unique(more)) == {0, 1} and 8 < more.sum() < 60


def test_dq_and_variance_go_with_the_frame(folder):
    names = []
    for k in (1, 2, 3):
        data, header = _ours(f"s{k}.fits")
        flags = np.zeros(data.shape, np.uint16)
        flags[10 + 5 * k, 7 + 3 * k] = dq.COSMIC_RAY
        fits.HDUList([fits.PrimaryHDU(header=header), fits.ImageHDU(data, name="SCI"),
                      fits.ImageHDU(np.full(data.shape, 25.0, f32), name="VAR"),
                      fits.ImageHDU(flags, name="DQ")]).writeto(f"d{k}.fits")
        names.append(f"d{k}")
    get_task("lscombine").run(input=names, output="o", scale="exposure", logfile="",
                              interptype="linear")
    get_task("lscombine").run(input=names, output="p", scale="exposure", logfile="",
                              interptype="linear", masktype="none")
    with fits.open("o.fits") as clean, fits.open("p.fits") as hit:
        assert hit["SCI"].data.max() > clean["SCI"].data.max() + 500
        var = clean["VAR"].data[15:35, 8:30]
        assert 2 < np.median(var) < 12
        assert (clean["DQ"].data[clean["SCI"].data == 0] & dq.NO_DATA).all()


def test_lscombine_refuses_what_it_cannot_do(folder):
    with pytest.raises(ValueError, match="2-D"):
        get_task("lscombine").run(input=["one"], output="o")
    with pytest.raises(ValueError, match="no pixel falls"):
        get_task("lscombine").run(input=["s1", "s2"], output="o", y1=9000.0, y2=9100.0)
