"""convolve, gauss, gradient, laplace, mode, fmode, the ring filters and runmed against IRAF
2.18's: the type and every pixel of what they write, and what they print.

tests/data/iraf_imfilter holds the images (imf_inputs.py), the cases (imf_cases.py) and IRAF's
answers (run.py -> imfilter.npz, index.json). IRAF's runmed does not run in 64 bits: its
answers are of the same source with two pointers mended (run.py says which).
"""

from __future__ import annotations

import functools
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import convolve, plio, runmed
from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_imfilter"
PIXELS = np.load(HERE / "imfilter.npz")["pixels"]
INDEX = json.loads((HERE / "index.json").read_text(encoding="utf-8"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load("imf_cases").CASES
WHERE, at = {}, 0
for _name, _entry in INDEX.items():
    WHERE[_name] = []
    for _kind, _shape in _entry["images"]:
        WHERE[_name].append((_kind, _shape, at))
        at += int(np.prod(_shape))
REFUSED = [c for c in CASES if "error" in INDEX[c]]
#: IRAF's runmed errs in these (core/runmed.py).
ERRS = [f"runmed-{c}" for c in ("4", "clip", "clip7", "clipexcl", "navg", "mask5", "intclip",
                                "intshort")]


@pytest.fixture(scope="session")
def fresh(tmp_path_factory):
    where = tmp_path_factory.mktemp("imfilter")
    _load("imf_inputs").write(where)
    return where


@pytest.fixture
def folder(fresh, monkeypatch):
    monkeypatch.chdir(fresh)
    return fresh


def _gold(case: str) -> list:
    return [(kind, PIXELS[start:start + int(np.prod(shape))].reshape(shape))
            for kind, shape, start in WHERE[case]]


def _run(case: str, **more):
    """The result, and the images and masks written, in IRAF's order."""
    task, params = CASES[case]
    params = dict(params) | more
    if task == "convolve":
        params.setdefault("kernel", "")
    number = f"{list(CASES).index(case) + 1:03d}"
    if task == "runmed":
        params["input"] = [f"{n}.fits" for n in params["input"].split(",")]
        count = range(1, len(params["input"]) + 1)
        files = [f"o{number}_{k}.fits" for k in count] + [f"p{number}_{k}.pl" for k in count]
        params |= {"output": ",".join(files[:len(count)]),
                   "masks": ",".join(files[len(count):])}
    else:
        root, bracket, section = params["input"].partition("[")
        params["input"] = [f"{root}.fits{bracket}{section}"]
        files = [f"o{number}.fits"]
        params["output"] = files[0]
    return get_task(task).run(format="iraf", **params), files


def _pixels(name: str):
    if name.endswith(".pl"):
        return 16, plio.read(name)[0]
    with fits.open(name, do_not_scale_image_data=True) as hdul:
        return hdul[0].header["BITPIX"], np.array(hdul[0].data)


def _plain(lines) -> list[str]:
    return [re.sub(r"\.fits", "", line).strip() for line in lines if line.strip()]


@pytest.mark.parametrize("case", [c for c in CASES if c not in REFUSED and c not in ERRS])
def test_every_pixel_is_irafs(folder, case):
    result, files = _run(case)
    gold = _gold(case)
    assert len(gold) == len(files)
    for name, (kind, theirs) in zip(files, gold, strict=True):
        bitpix, ours = _pixels(name)
        assert bitpix == kind
        np.testing.assert_array_equal(ours.astype(np.float32), theirs, err_msg=name)
    assert _plain(result.data.get("text", [])) == _plain(INDEX[case]["said"])


@pytest.mark.parametrize("case", REFUSED)
def test_what_iraf_refuses(folder, case):
    with pytest.raises(ValueError, match=r"(?i)dimension|2D"):
        _run(case)


@pytest.mark.parametrize("case", ERRS)
def test_irafs_runmed_done_its_way(folder, monkeypatch, case):
    """With its errors put in, the pixels are IRAF's, where it does not read memory that is
    not the pixels': where nothing is left after the clipping."""
    _, files = _run(case)
    right = [_pixels(f)[1] for f in files]
    monkeypatch.setattr(runmed, "value", functools.partial(runmed.value, as_iraf=True))
    monkeypatch.setattr(runmed, "short", functools.partial(runmed.short, as_iraf=True))
    _, files = _run(case)
    changed, half = 0, len(files) // 2
    for k in range(half):
        used = _pixels(files[k + half])[1]
        kept = used != 0
        assert kept.mean() > 0.9
        for j in (k, k + half):
            ours = _pixels(files[j])[1].astype(np.float32)
            np.testing.assert_array_equal(ours[kept], _gold(case)[j][1][kept])
            changed += int((ours != right[j]).sum())
    assert changed


def test_clipping_keeps_values_equal_to_the_lowest():
    stack = np.array([5, 5, 5, 6, 90], np.float32).reshape(5, 1)
    value, used = runmed.value(stack, np.zeros((5, 1)), nclip=2.0)
    assert value[0] == 5 and used[0] == 1


def test_the_mode_of_a_flat_distribution():
    """No value over the median + 2 sigma: IRAF leaves the mode as it was in memory."""
    values = np.concatenate([np.linspace(0, 100, 200), np.full(40, 70.0)])
    assert runmed.statistics(values)[3] == pytest.approx(70, abs=3)
    assert runmed.statistics(np.full(50, 7.0))[3] == 7


def test_the_sample_goes_over_the_whole_image():
    data = np.arange(1200 * 900, dtype=np.float32).reshape(1200, 900)
    values = runmed.sample(data)
    assert len(values) == 100000 and values.min() < 10000 and values.max() > 1070000
    mask = np.zeros(data.shape)
    mask[:, ::2] = 1
    assert (runmed.sample(data, mask) % 2 == 1).all()


@pytest.mark.parametrize("ratio, theta, bilinear", [(1, 0, True), (0.5, 0, True),
                                                    (0.5, 90, False), (0.3, 30, True)])
def test_a_gaussian_adds_to_one(ratio, theta, bilinear):
    kernel, column, _ = convolve.gauss_kernels(2.0, ratio, theta, 4.0, bilinear)
    assert kernel.sum() == pytest.approx(1, abs=1e-6)
    assert column is None or column.sum() == pytest.approx(1, abs=1e-6)


def test_a_gradient_is_the_slope():
    y, x = np.mgrid[:20, :20]
    for angle, slope in ((0, 1), (90, 3), (180, -1), (270, -3)):
        out = convolve.convolve(x + 3.0 * y, convolve.gradient_kernel(angle))
        np.testing.assert_allclose(out[2:-2, 2:-2], slope, atol=1e-4)


def test_what_is_refused(folder):
    def fails(task, match, **params):
        with pytest.raises((ValueError, FileNotFoundError), match=match):
            get_task(task).run(output="no.fits", **params)

    fails("convolve", "kernel is missing", input=["r.fits"], kernel="")
    fails("convolve", "kernel is missing", input=["r.fits"], kernel="1 2 1", bilinear=True)
    fails("convolve", "not a number", input=["r.fits"], kernel="1 2 x")
    fails("convolve", "different lengths", input=["r.fits"], kernel="1 2 3; 4 5")
    fails("convolve", "one row each", input=["r.fits"], kernel="1 2; 3 4", ykernel="1")
    fails("convolve", "not symmetric", input=["r.fits"], kernel="1 2 3", radsym=True)
    fails("gauss", "1D Gaussian", input=["r.fits"], sigma=2.0, ratio=0.0, theta=30.0)
    fails("gauss", "out of bounds", input=["tiny.fits"], sigma=3.0, boundary="reflect")
    fails("rmedian", "less than router", input=["r.fits"], rinner=3.0, router=2.0)
    fails("rmode", "1D ring", input=["r.fits"], rinner=0.0, router=2.0, ratio=0.0, theta=9.0)
    fails("frmedian", "no pixels between", input=["r.fits"], rinner=1.1, router=1.3)
    three = ["i1.fits", "i2.fits", "i3.fits"]
    with pytest.raises(ValueError, match="exceeds number of images"):
        get_task("runmed").run(input=three, output="a.fits,b.fits,c.fits", window=5)
    for scale, match in (("median", "Bad scale"), ("@no.txt", "no file"),
                         ("@five.txt", "5 numbers for 3"), ("!NOKEY", "no NOKEY keyword")):
        with pytest.raises((ValueError, FileNotFoundError), match=match):
            get_task("runmed").run(input=three, output="a.fits,b.fits,c.fits", window=3,
                                   scale=scale)
    with pytest.raises(ValueError, match="sizes are not the same"):
        get_task("runmed").run(input=["i1.fits", "i2.fits", "r.fits"], window=3,
                               output="a.fits,b.fits,c.fits")


def test_an_output_of_integers_is_told(folder):
    result = get_task("gradient").run(input=["s.fits"], output="g.fits", gradient="0")
    assert any("holds integers" in str(w) for w in result.warnings)
