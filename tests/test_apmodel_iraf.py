"""apfit, apnormalize, apflatten, apmask and apnoise against IRAF 2.18's, on IRAF's own
apertures. The cases are in tests/data/iraf_apmodel (run.py says how they were made)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import apextract, apmodel, database, plio
from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_apmodel"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load("apmodel_cases").CASES
ASIDE = dict(find=False, recenter=False, resize=False, trace=False)
#: IRAF's names for what harwood calls otherwise.
NAMES = {"threshold": "floor", "function": "f_function", "order": "f_order",
         "niterate": "f_niterate"}


@pytest.fixture(scope="module")
def gold():
    with np.load(HERE / "sessions.npz") as held:
        return {name: held[name] for name in held.files}


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    folder = tmp_path_factory.mktemp("apmodel")
    _load("apmodel_inputs").write(folder)
    return folder


@pytest.fixture
def night(frames, tmp_path, monkeypatch):
    for path in frames.glob("*.fits"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    (tmp_path / "database").mkdir()
    for path in (HERE / "database").glob("ap[sf]*"):
        (tmp_path / "database" / path.name).write_bytes(path.read_bytes())
    monkeypatch.chdir(tmp_path)
    return tmp_path


def given(params):
    named = {NAMES.get(key, key): value for key, value in params.items()}
    if named.get("floor") == "INDEF":
        named["floor"] = None
    return named


def pixels(path):
    with fits.open(path, memmap=False) as hdus:
        hdu = next(h for h in hdus if h.data is not None)
        return np.array(hdu.data), hdus[0].header.copy()


@pytest.mark.parametrize("name", [n for n in CASES if n[0] in "fnl"])
def test_images(name, night, gold):
    task, frame, params = CASES[name]
    get_task(task).run(input=f"{frame}.fits", output="o.fits", **ASIDE, **given(params))
    ours, header = pixels("o.fits")
    theirs = gold[name]
    # single precision, over thousands of sums; Marsh's polynomials solve worse equations
    loose = 2e-3 if "marsh" in name else 3e-5
    scale = np.abs(theirs)
    if "difference" in name:        # what is left of a subtraction has the frame's rounding
        scale = np.abs(pixels(f"{frame}.fits")[0]) + scale
    assert np.all(np.abs(ours - theirs) <= loose * scale + 1e-6)
    np.testing.assert_array_equal(ours == 1, theirs == 1)
    whole = task != "apfit" or params["fittype"] == "ratio"
    assert header["CCDMEAN"] == (1.0 if whole else 321.5)


@pytest.mark.parametrize("name", [n for n in CASES if n[0] == "k"])
def test_masks(name, night, gold):
    _, frame, params = CASES[name]
    get_task("apmask").run(input=f"{frame}.fits", output="o.pl", **ASIDE, **params)
    get_task("apmask").run(input=f"{frame}.fits", output="o.fits", **ASIDE, **params)
    mask, _ = plio.read("o.pl")
    theirs = np.unpackbits(gold[name], axis=1)[:, :mask.shape[1]]
    np.testing.assert_array_equal(mask, theirs)
    np.testing.assert_array_equal(pixels("o.fits")[0], theirs)


def drawn(words):
    """The last window of IRAF's graph, and the lines in it, in its coordinates."""
    w, i, window, lines = np.asarray(words, "<i2"), 0, None, []
    while i < len(w) - 2:
        code, length = int(w[i + 1]), int(w[i + 2])
        a, i = w[i + 3:i + length], i + length
        if code == 26:
            v = np.frombuffer(a[1:].tobytes(), "<f4")[::2]
            found = [v[k:k + 8] for k in range(0, len(v), 12) if v[k] != v[k + 1]
                     and list(v[k:k + 8]) != [0, 1] * 4]
            if found:
                window, lines = found[-1], []
        elif code == 9:
            lines.append((a[1:1 + 2 * int(a[0])].astype(int) & 0xffff).reshape(-1, 2))
    x1, x2, y1, y2, s1, s2, t1, t2 = window
    return [np.column_stack([x1 + (p[:, 0] / 32767 - s1) / (s2 - s1) * (x2 - x1),
                             y1 + (p[:, 1] / 32767 - t1) / (t2 - t1) * (y2 - y1)])
            for p in lines], (x2 - x1) / 1e4, (y2 - y1) / 1e4


@pytest.mark.parametrize("name", [n for n in CASES if n[0] == "q"])
def test_noise_with_irafs_sky_and_errors(name, night):
    _, image, params = CASES[name]
    data, header = pixels(f"{image}.fits")
    frame = apextract.frame(data.astype(float), header["DISPAXIS"])
    aps = [apextract.from_record(r, frame.shape[0])
           for r in database.read(image, ".", prefix="ap").extra["apertures"]]
    results = apextract.extract(frame, aps, background=params.get("background", "none"),
                                weights="variance", gain=2.0, readnoise=5.0, models=True)
    found = apmodel.noise(frame, aps, results, params["dmin"], params["dmax"],
                          params["nbins"], 2.0, as_iraf=True)
    lines, dx, dy = drawn(json.loads((HERE / "noise.json").read_text("utf-8"))[name])
    curve = lines[-1]
    np.testing.assert_allclose(curve[:, 0], found.value, atol=2 * dx)
    np.testing.assert_allclose(curve[:, 1], apmodel.expected(found.value, 2.0, 5.0),
                               atol=2 * dy)
    bars = {round(float(np.median(p[:, 0])), 0): p for p in lines[:-1] if len(p) == 6}
    assert len(bars) == params["nbins"] == (found.pixels > 10).sum()
    for (_, bar), value, sigma, error in zip(sorted(bars.items()), found.value, found.sigma,
                                             found.error, strict=True):
        assert np.median(bar[:, 0]) == pytest.approx(value, abs=float(2 * dx))
        # IRAF gives the error as the bar's whole length
        assert bar[:, 1].min() == pytest.approx(sigma - error / 2, abs=float(3 * dy))
        assert bar[:, 1].max() == pytest.approx(sigma + error / 2, abs=float(3 * dy))


def test_noise_of_a_known_detector(tmp_path, monkeypatch):
    """The scatter comes out as put in, and its error as the scatter's own is known."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(5)
    y, x = np.mgrid[0:1200, 0:41].astype(float)
    light = 100 + 600 * np.exp(-((x - 20) ** 2) / (2 * 3.0 ** 2))
    frame = (rng.poisson(light * 2.0) + rng.normal(0, 6.0, x.shape)) / 2.0
    fits.writeto("star.fits", frame.astype("f4"))
    result = get_task("apnoise").run(
        input="star.fits", output="n.txt", resize=False, lower=-6.0, upper=6.0,
        background="median", b_sample="-18:-12,12:18", gain=2.0, readnoise=6.0, dmin=100.0,
        dmax=700.0, nbins=6, device="n.svg")
    assert {Path(p).name for p in result.outputs} >= {"n.txt", "n.svg"}
    table = np.loadtxt("n.txt")
    value, sigma, error, expected, n = table.T
    np.testing.assert_allclose(sigma, expected, rtol=0.12)
    np.testing.assert_allclose(error, sigma / np.sqrt(2 * n), rtol=0.25)


def test_the_model_and_the_rest_make_the_frame(night):
    task = get_task("apfit")
    task.run(input="star2.fits", output="fit.fits", fittype="fit", **ASIDE)
    task.run(input="star2.fits", output="diff.fits", fittype="difference", **ASIDE)
    whole = pixels("fit.fits")[0] + pixels("diff.fits")[0]
    np.testing.assert_allclose(whole, pixels("star2.fits")[0], rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize("axis", [1, 2])
def test_variance_follows_the_flat(night, axis):
    data, header = pixels(f"fib{axis}.fits")
    fits.HDUList([fits.PrimaryHDU(header=header), fits.ImageHDU(data, name="SCI"),
                  fits.ImageHDU(np.abs(data) + 9, name="VAR")]).writeto("v.fits")
    (night / "database" / "apv").write_text(
        (night / "database" / f"apfib{axis}").read_text().replace(f"fib{axis}", "v"))
    get_task("apnormalize").run(input="v.fits", output="n.fits", f_order=4, **ASIDE)
    with fits.open("n.fits", memmap=False) as hdus:
        flat, var = hdus["SCI"].data, hdus["VAR"].data
    inside = flat != 1
    np.testing.assert_allclose(var[inside], ((np.abs(data) + 9) * (flat / data) ** 2)[inside],
                               rtol=1e-4)
    assert np.all(var[~inside] == 0)


def test_a_constant_through_a_lamp_is_said(night):
    task = get_task("apflatten")
    plain = task.run(input="fib2.fits", output="a.fits", **ASIDE)
    assert any("colour stays" in str(w) for w in plain.warnings)
    better = task.run(input="fib2.fits", output="b.fits", f_order=5, **ASIDE)
    assert not any("colour stays" in str(w) for w in better.warnings)


@pytest.mark.parametrize("task", ["apfit", "apscatter"])
def test_spectra_do_not_take_the_images_name(night, task):
    result = get_task(task).run(input="star2.fits", output="o.fits", extract=True, **ASIDE)
    written = [Path(p).name for p in result.outputs]
    assert "o.fits" in written and "star2.ms.fits" in written
    assert pixels("o.fits")[0].shape == pixels("star2.fits")[0].shape


def test_irafs_apertures_are_read_and_kept(night):
    theirs = (night / "database" / "apfib2").read_text()
    aps = [apextract.from_record(r, 240)
           for r in database.read("fib2", ".", prefix="ap").extra["apertures"]]
    assert [a.number for a in aps] == [1, 2, 3, 4, 5]
    get_task("apmask").run(input="fib2.fits", output="o.pl", **ASIDE)
    assert (night / "database" / "apfib2.iraf").read_text() == theirs
    again = [apextract.from_record(r, 240)
             for r in database.read("fib2", ".", prefix="ap").extra["apertures"]]
    x = np.arange(1.0, 241)
    for one, other in zip(aps, again, strict=True):
        np.testing.assert_allclose(other.centre_at(x), one.centre_at(x), atol=1e-4)
        assert (one.low, one.high) == pytest.approx((other.low, other.high))


def test_nothing_to_measure(night):
    with pytest.raises(ValueError, match="more than ten pixels"):
        get_task("apnoise").run(input="star2.fits", output="n.txt", dmin=1e6, dmax=2e6,
                                **ASIDE)
