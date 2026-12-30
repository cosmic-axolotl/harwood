"""mkskycor, mkskyflat, mkillumcor, mkillumflat and mkfringecor against IRAF 2.18's. The
sessions are in tests/data/iraf_mkillum (run.py says how they were made)."""

import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import illum
from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_mkillum"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load("mi_cases").CASES
GOLD = dict(np.load(HERE / "mkillum.npz"))
#: Where IRAF is wrong: the tests below say how.
WRONG = {"sky_odd", "sky_whole", "sky_whole_noclip"}
#: IRAF leaves the flat's level in, when the flat's header does not have it.
LEVEL = {"skyflat", "skyflat_raw"}


@pytest.fixture
def frames(tmp_path, monkeypatch):
    _load("mi_inputs").write(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def session(name, **more):
    task, image, own, proc = CASES[name]
    given = {key: {"yes": True, "no": False}.get(value, value)
             for key, value in (own | proc).items()}
    result = get_task(task).run(**dict(input=[f"{image}.fits"], output=f"{name}_o.fits",
                                       ccdtype="", order=1, niterate=1) | given | more)
    return result, fits.getdata(f"{name}_o.fits"), fits.getheader(f"{name}_o.fits")


@pytest.mark.parametrize("name", [name for name in CASES if name not in WRONG])
def test_the_pixels_are_irafs(frames, name):
    result, mine, header = session(name)
    iraf = GOLD[name]
    if name in LEVEL:
        assert np.allclose(iraf / mine, 19692.45, rtol=1e-6)
    else:
        assert np.array_equal(mine.astype("f4"), iraf)
    assert header["IMAGETYP"] == str(GOLD[f"{name}.type"])
    assert header["CCDMEAN"] == pytest.approx(mine.mean(dtype=float), rel=1e-5)
    zeros = re.search(r"Warning: (\d+) divisions by zero", str(GOLD[f"{name}.log"]))
    assert bool(zeros) == any("divisions by zero" in str(w) for w in result.warnings)
    if zeros:
        # in the lines at the edge, all the same, mkillumcor of IRAF counts them once
        count = int((mine == 3.0).sum()) \
            if name == "lamp_zeros" else int(zeros[1])
        assert any(f"{count} divisions" in str(w) for w in result.warnings)


def test_the_log_is_irafs(frames):
    session("skyflat_raw", logfile="log")
    said = [line.split(": ", 1)[1][13:] for line in
            Path("log").read_text(encoding="utf-8").splitlines()]
    iraf = [line.split(": ", 1)[1][13:] for line in
            str(GOLD["skyflat_raw.log"]).splitlines()]
    assert said[:4] == iraf[:4]
    assert said[-1] == "Sky flat created from rawsky.fits and flat.fits"


def test_the_first_line_does_not_stay_in_the_average():
    """With boxes that differ by an odd number IRAF takes the lines out one late, and the
    first never: here a bright first line, of a flat image, is in the last ones."""
    image = np.full((64, 60), 1000.0, np.float32)
    image[0] = 2000.0
    boxes = illum.boxes(5, 15, 60)
    for most in (16, 17):
        smooth, _ = illum.illumination(image, boxes, illum.boxes(5, most, 64), None)
        assert (smooth[9:] == 1000.0).all()
    assert illum.boxes(5, 16, 64) == (5, 17)
    assert illum.boxes(5, 0.25, 512) == (5, 129)


def test_a_box_of_the_whole_image_is_the_mean_of_what_is_in_it(frames):
    """IRAF, with one buffer for all the lines, loses them: 1732 for a sky of 780."""
    _, mine, _ = session("sky_whole_noclip")
    sky = fits.getdata("sky.fits").astype(float)
    assert mine[40, 26] == pytest.approx(sky[-5:, 2:].mean(), rel=1e-5)
    assert mine[19, 26] == pytest.approx(sky[:39, 2:].mean(), rel=1e-5)
    assert GOLD["sky_whole_noclip"][40, 26] > 1700


@pytest.mark.parametrize("ny, nx, least, most", [
    (1, 9, 5, 0.25), (9, 1, 5, 0.25), (6, 6, 5, 0.25), (7, 8, 5, 1000), (8, 7, 2, 1000),
    (20, 21, 1, 2), (33, 32, 6, 9)])
@pytest.mark.parametrize("clip", [None, (2.5, 2.5)])
def test_any_size_and_any_box(ny, nx, least, most, clip):
    smooth, counts = illum.illumination(np.full((ny, nx), 7.0), illum.boxes(least, most, nx),
                                        illum.boxes(least, most, ny), clip)
    assert np.allclose(smooth, 7.0, rtol=1e-6)
    assert counts.shape == (ny, nx) and counts.min() >= 1


def test_the_corrections_do_what_they_are_for(frames):
    """A lamp and a sky that light the detector differently: with mkskycor's image, with
    mkskyflat's flat, or with mkillumcor's or mkillumflat's when the sky is even."""
    y, x = np.mgrid[0:120, 0:120] / 120.0
    rng = np.random.default_rng(3)
    pixels = rng.normal(1.0, 0.02, x.shape)
    lamp = 1.0 + 0.3 * x - 0.2 * y
    light = 1.0 - 0.1 * (x - 0.5) ** 2 + 0.05 * y

    def put(name, data, kind):
        fits.writeto(name, data.astype("f4"), fits.Header(dict(IMAGETYP=kind, EXPTIME=10.0)))

    def flatness(image):
        data = fits.getdata(image)[8:-8, 8:-8].astype(float)
        return data.std() / data.mean()

    def run(task, image, output, **more):
        get_task(task).run(input=[image], output=output, ccdtype="", **more)

    put("lampflat.fits", 20000 * lamp * pixels, "flat")
    put("blank.fits", 1000 * light * pixels, "object")
    put("even.fits", 1000 * pixels, "object")
    boxes = dict(xboxmax=11, yboxmax=11)
    run("ccdproc", "blank.fits", "f.fits", flatcor=True, flat="lampflat.fits")
    assert flatness("f.fits") > 0.05
    run("mkskycor", "blank.fits", "ill.fits", flatcor=True, flat="lampflat.fits", **boxes)
    run("ccdproc", "blank.fits", "a.fits", flatcor=True, flat="lampflat.fits", illumcor=True,
        illum="ill.fits")
    assert flatness("a.fits") < 2e-3
    run("mkskyflat", "blank.fits", "skyf.fits", flatcor=True, flat="lampflat.fits", **boxes)
    run("ccdproc", "blank.fits", "b.fits", flatcor=True, flat="skyf.fits")
    assert flatness("b.fits") < 2e-3
    # from mkskycor's own image it is the same flat
    run("mkskyflat", "ill.fits", "again.fits", flat="lampflat.fits")
    assert np.allclose(fits.getdata("again.fits"), fits.getdata("skyf.fits"), rtol=1e-5)
    run("mkillumcor", "lampflat.fits", "lampill.fits", **boxes)
    run("ccdproc", "even.fits", "c.fits", flatcor=True, flat="lampflat.fits", illumcor=True,
        illum="lampill.fits")
    assert flatness("c.fits") < 6e-3
    run("mkillumflat", "lampflat.fits", "onlypixels.fits", **boxes)
    run("ccdproc", "even.fits", "d.fits", flatcor=True, flat="onlypixels.fits")
    assert flatness("d.fits") < 6e-3


def test_the_fringes_come_off(frames):
    result = get_task("mkfringecor").run(input=["fringes.fits"], output="fr.fits",
                                         ccdtype="")
    assert not result.warnings or all("gain" in str(w) or "variance" in str(w)
                                      for w in result.warnings)
    get_task("ccdproc").run(input=["fringes.fits"], output="clean.fits", fringecor=True,
                            fringe="fr.fits")
    before, after = (np.diff(fits.getdata(n), 2, axis=1)[5:-5, 5:-5]
                     for n in ("fringes.fits", "clean.fits"))
    assert after.std() < 0.15 * before.std()


def test_the_variance_is_that_of_the_average():
    rng = np.random.default_rng(5)
    boxes = illum.boxes(3, 9, 30), illum.boxes(3, 9, 30)
    many = np.array([illum.illumination(rng.normal(0, 2, (30, 30)), *boxes, None)[0]
                     for _ in range(800)])
    _, counts = illum.illumination(np.ones((30, 30)), *boxes, None)
    ratio = many.var(axis=0) / (4.0 / counts)
    assert ratio.mean() == pytest.approx(1.0, abs=0.03)
    assert ratio.min() > 0.75 and ratio.max() < 1.3


def test_what_is_wrong_is_said(frames):
    result = get_task("mkskycor").run(input=["rawsky.fits"], output="a.fits", ccdtype="")
    assert any("has not been divided by a flat" in str(w) for w in result.warnings)
    with pytest.raises(ValueError, match="needs the flat"):
        get_task("mkskyflat").run(input=["sky.fits"], output="b.fits", ccdtype="")
    with pytest.raises(ValueError, match="has not the pixels|section"):
        get_task("mkskyflat").run(input=["rawsky.fits"], output="b.fits", flat="flat.fits")
    with pytest.raises(ValueError, match="none of the 1 images is of type 'flat'"):
        get_task("mkillumcor").run(input=["sky.fits"], output="b.fits")
    session("sky")
    result = get_task("mkskycor").run(input=["sky_o.fits"], output="c.fits", ccdtype="")
    assert any("already marked MKILLUM" in str(w) for w in result.warnings)
    assert np.array_equal(fits.getdata("c.fits"), fits.getdata("sky_o.fits"))


def test_in_place_and_the_plan(frames):
    before = fits.getdata("flat.fits", memmap=False)
    task = get_task("mkillumflat")
    plan = task.plan(task.Params(input=["flat.fits"], inplace=True))
    assert [step.action for step in plan][-3:] == ["smooth", "make", "write"]
    assert np.array_equal(fits.getdata("flat.fits", memmap=False), before)
    task.run(input=["flat.fits"], inplace=True)
    header = fits.getheader("flat.fits")
    assert "Illumination flat created" in header["ILLUMFLT"]
    assert fits.getdata("flat.fits", memmap=False).std() < before.std()
