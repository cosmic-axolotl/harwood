"""wphot, fitpsf, polyphot, polymark and aptest against IRAF 2.18's own files, and
center and fitsky as IRAF writes them.

tests/data/iraf_apphot5 holds what IRAF wrote (sessions.json) in 35 sessions
(ap5_cases.py) on the field of ap5_inputs.py: every weight, function and noise
model, bad pixels, stars at the edge, emission off, datapars' scale, rejection,
polygons listed, centred and drawn, and the cursor files of each task. The
files are compared line for line, but for who wrote them and when. Where IRAF
is wrong, LOOSE says what differs and why.
"""

import json
import math
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from harwood.core import catalog, display
from harwood.core.registry import get_task

DATA = Path(__file__).parent / "data" / "iraf_apphot5"
sys.path.insert(0, str(DATA))

import ap5_inputs  # noqa: E402
from ap5_cases import CASES  # noqa: E402

GOLD = json.loads((DATA / "sessions.json").read_text(encoding="utf-8"))
WHO = ("#K IRAF ", "#K USER ", "#K HOST ", "#K DATE ", "#K TIME ")

#: case: (how many lines differ, how far apart their numbers may be, the columns left out)
LOOSE = {
    # polyphot's MERR of a polygon with no light over the sky is whatever was in
    # memory: harwood's is INDEF.
    "y_edges": (1, 0, {4}), "y_edges_bad": (1, 0, {4}),
    # With emission off IRAF divides the noise by all the counts in the polygon
    # instead of by what is missing from the sky.
    "y_neg": (5, 0, {4}),
    # A polygon IRAF has moved carries the rounding of each place it has been to.
    "y_coords": (3, 1e-5, set()), "y_keys": (1, 1e-5, set()),
    # elgauss with emission off: IRAF starts the fit from a peak of the wrong sign
    # and stops elsewhere, as near to the same minimum; on stars almost round the
    # angle moves, and which axis is the longer, whose errors IRAF does not turn.
    "f_ell_neg": (12, 1e-3, {2, 3, 4}),
}


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    folder = tmp_path_factory.mktemp("apphot5")
    ap5_inputs.write(folder, harwood=True)
    return folder


@pytest.fixture
def here(work, monkeypatch):
    monkeypatch.chdir(work)
    return work


def lines(path) -> list[str]:
    text = Path(path).read_text(encoding="utf-8")
    return [line for line in text.splitlines() if not line.startswith(WHO)]


def run(name, output, **more):
    task, image, given = CASES[name]
    given = dict(given)
    if "apertures" in given:
        given["apertures"] = [float(v) for v in given["apertures"].split(",")]
    return get_task(task).run(image=f"{image}.fits", **given, output=output, **more)


@pytest.mark.parametrize("name", [n for n in CASES if n != "m_keys"])
def test_the_file_is_iraf_s(here, name):
    run(name, f"{name}.out", format="iraf")
    ours, theirs = lines(f"{name}.out"), GOLD[f"{name}.out"]
    assert len(ours) == len(theirs)
    differ = [(a, b) for a, b in zip(ours, theirs, strict=True) if a != b]
    count, close, skip = LOOSE.get(name, (0, 0, set()))
    assert len(differ) <= count, differ[:3]
    for a, b in differ:
        a, b = a.split(), b.split()
        assert len(a) == len(b)
        for k, (one, two) in enumerate(zip(a, b, strict=True)):
            if one != two and k not in skip:
                assert math.isclose(float(one), float(two), rel_tol=close), (a, b)


@pytest.mark.parametrize("name", [n for n in CASES if n != "m_keys"])
def test_the_table_has_the_same_stars(here, name):
    run(name, f"{name}.ecsv")
    table = catalog.read(Path(f"{name}.ecsv"))
    records = [line for line in GOLD[f"{name}.out"] if line.startswith(("field", "dark"))]
    assert list(table["id"]) == [int(r.split()[3]) for r in records]
    if "lid" in table.colnames:
        assert list(table["lid"]) == [int(r.split()[5]) for r in records]


def test_polymark_writes_iraf_s_two_files(here, tmp_path):
    _, image, given = CASES["m_keys"]
    ver, coo = tmp_path / "m.ver", tmp_path / "m.coo"
    result = get_task("polymark").run(image=f"{image}.fits", polygons=ver, coords=coo, **given)
    assert lines(ver) == GOLD["m_keys.out"]
    assert lines(coo) == GOLD["m_keys.coo"]
    assert result.data["polygons"] == 2
    # Again: the new polygons go after the ones there.
    get_task("polymark").run(image=f"{image}.fits", polygons=ver, coords=coo, **given)
    assert lines(ver) == 2 * GOLD["m_keys.out"]


def test_what_polymark_draws_polyphot_measures(here, tmp_path):
    _, image, given = CASES["m_keys"]
    ver, coo, ply = tmp_path / "m.ver", tmp_path / "m.coo", tmp_path / "m.ply"
    marked = get_task("polymark").run(image=f"{image}.fits", polygons=ver, coords=coo, **given)
    result = get_task("polyphot").run(image=f"{image}.fits", polygons=ver, coords=coo,
                                      output=ply)
    assert result.data["polygons"] == marked.data["centres"]


def test_polymark_with_nothing_drawn_says_how(here, tmp_path):
    keys = tmp_path / "none.cur"
    keys.write_text("10 10 1 q\n", encoding="utf-8")
    result = get_task("polymark").run(image="field.fits", icommands=str(keys),
                                      polygons=tmp_path / "n.ver", coords=tmp_path / "n.coo")
    assert not result.outputs and "nothing was written" in str(result.warnings[0])
    assert not (tmp_path / "n.ver").exists()


def test_polyphot_s_sky_over_the_polygon_is_told(here, tmp_path):
    result = get_task("polyphot").run(image="field.fits", polygons="shapes.ver", annulus=2.0,
                                      dannulus=5.0, output=tmp_path / "a.ply")
    assert any("inside a polygon" in str(w) for w in result.warnings)


def test_scale_is_units_per_pixel(here, tmp_path):
    """0.5 arcsec a pixel: an aperture of 1.5 arcsec has a radius of 3 pixels."""
    given = dict(image="field.fits", coords="stars.coo")
    get_task("phot").run(**given, scale=0.5, apertures=[1.5], annulus=5.0, dannulus=5.0,
                         cbox=2.5, fwhmpsf=1.25, maxshift=0.5, output=tmp_path / "a")
    get_task("phot").run(**given, apertures=[3.0], annulus=10.0, dannulus=10.0, cbox=5.0,
                         fwhmpsf=2.5, maxshift=1.0, output=tmp_path / "b")
    one, two = catalog.read(tmp_path / "a"), catalog.read(tmp_path / "b")
    assert np.array_equal(one["mag"], two["mag"]) and np.array_equal(one["area"], two["area"])


def test_the_errors_of_fitpsf_are_the_scatter_of_the_fits(tmp_path, monkeypatch):
    """IRAF's errors are the formal ones' square root over the square root of the
    pixels: harwood's are held to what repeating the observation gives."""
    from harwood.core import apphot, fitpsf

    rng = np.random.default_rng(3)
    y, x = np.mgrid[1:32, 1:32]
    star = 100 + 3000 * np.exp(-((x - 16.2) ** 2 + (y - 15.7) ** 2) / (2 * 1.8 ** 2))
    pars, dpars = fitpsf.PsfPars("radgauss", 11.0), apphot.DataPars(fwhmpsf=4.2)
    fits = [fitpsf.fit(rng.poisson(star).astype("f4"), 16.0, 16.0, pars, dpars)
            for _ in range(200)]
    for name in ("x", "rsigma", "amplitude", "sky"):
        scatter = np.std([f.values[name] for f in fits])
        formal = np.median([f.errors[name] for f in fits])
        assert 0.75 < formal / scatter < 1.33, name
    assert np.median([f.fwhm for f in fits]) == pytest.approx(1.8 * 2.35482, rel=0.01)


class Window:
    """The window as _in_window sees it: the keys come from a list."""

    def __init__(self, keys):
        self.keys, self.current, self.said = keys, 1, []
        self.frames = {1: SimpleNamespace(markers=[])}
        self.examine_done = SimpleNamespace(emit=lambda: None)
        self.key_hook = self.colon_hook = None

    def set_task_keys(self, *what): pass

    def _redraw(self): pass

    def log(self, text): self.said.append(text)

    def wait_for_examine(self):
        for x, y, key in self.keys:
            self.colon_hook(key) if key.startswith(":") else self.key_hook(key, x, y)


@pytest.mark.parametrize("name", ["w_keys", "f_keys", "y_keys", "m_keys"])
def test_the_window_s_keys_do_what_the_file_s_do(here, tmp_path, monkeypatch, name):
    from harwood.core import photsession

    task, image, given = CASES[name]
    given = dict(given)
    window = Window(photsession.read_commands(given.pop("icommands")))
    screen = SimpleNamespace(window=window, show=lambda *a, **k: None)
    monkeypatch.setattr(display, "get", lambda *a: screen)
    if task == "polymark":
        get_task(task).run(image=f"{image}.fits", polygons=tmp_path / "o",
                           coords=tmp_path / "c", interactive=True, **given)
    else:
        if "apertures" in given:
            given["apertures"] = [float(v) for v in given["apertures"].split(",")]
        get_task(task).run(image=f"{image}.fits", output=tmp_path / "o", interactive=True,
                           format="iraf", **given)
    ours, theirs = lines(tmp_path / "o"), GOLD[f"{name}.out"]
    assert sum(a != b for a, b in zip(ours, theirs, strict=True)) <= LOOSE.get(name, (0,))[0]
    marks = window.frames[1].markers
    assert marks and (marks[0].shape == ("path" if name[0] in "ym" else "circle"))


def test_aptest_is_iraf_s(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = get_task("aptest").run(imname="apt")
    assert set(result.data["differ"]) == {"daofind", "center", "fitsky", "qphot", "phot",
                                          "wphot", "polyphot", "radprof", "fitpsf"}
    assert not any(result.data["differ"].values()) and not result.warnings
    assert sorted(p.name for p in tmp_path.glob("apt*")) == ["apt.fits", "apt.log"]
    with pytest.raises(Exception, match="already exists"):
        get_task("aptest").run(imname="apt")


def test_aptest_sees_a_difference(tmp_path, monkeypatch):
    from harwood.tasks import polyphot

    monkeypatch.chdir(tmp_path)
    shutil.copytree(polyphot._DATA / "aptest", tmp_path / "d" / "aptest")
    shutil.copytree(polyphot._DATA / "daotest", tmp_path / "d" / "daotest")
    log = tmp_path / "d" / "aptest" / "aptest.log"
    text = log.read_text(encoding="utf-8")
    assert "4807.196" in text
    log.write_text(text.replace("4807.196", "4808.196"), encoding="utf-8")
    monkeypatch.setattr(polyphot, "_DATA", tmp_path / "d")
    result = get_task("aptest").run(imname="apt")
    assert result.data["differ"]["phot"] == 1 and result.warnings
