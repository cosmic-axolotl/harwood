"""starfocus and psfmeasure against IRAF 2.18's: the logs of 26 runs, and in 11 sessions of
their keys what they say, every title and where every curve and mark goes.

tests/data/iraf_obsutil holds the stars (star_inputs.py), the cases (star_cases.py) and
IRAF's answers (star_run.py -> star.json, star.npz).
"""

from __future__ import annotations

import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from harwood.core import psfmeasure, starfocusplot
from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_obsutil"
GOLD = json.loads((HERE / "star.json").read_text(encoding="utf-8"))
POINTS, MARKS = (np.load(HERE / "star.npz")[k].astype(float) for k in ("points", "marks"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES = _load("star_cases").CASES
PLAIN = [n for n in CASES if not n.startswith("keys-")]
SESSIONS = [n for n in CASES if n.startswith("keys-")]
STARTS, _at, _of = {}, 0, 0
for _name, _entry in GOLD.items():
    for _n, _frame in enumerate(_entry.get("frames", [])):
        STARTS[_name, _n] = _at, _of
        _at, _of = _at + _frame["size"], _of + len(_frame["marks"])


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    where = tmp_path_factory.mktemp("star")
    _load("star_inputs").write(where)
    return where


@pytest.fixture
def here(folder, monkeypatch):
    monkeypatch.chdir(folder)
    return folder


def _run(name, **more):
    task, names, given, image, _ = CASES[name]
    Path("image.cur").write_text(image, encoding="utf-8")
    given = {k: {"yes": True, "no": False}.get(v, v) for k, v in given.items()}
    result = get_task(task).run(**{"images": names.split(","), "imagecur": "image.cur",
                                   "logfile": "", "interactive": False, **given, **more})
    lines = [line.replace(".fits", "").strip() for line in result.stdout[1:]]
    return result, [line for line in lines if line]


def _same(ours, theirs, name):
    """Word by word; a fit's width may be one off in its last digit."""
    theirs = [line.strip() for line in theirs if line.strip()]
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs, strict=True):
        a, b = a.split(), b.split()
        if a == b:
            continue
        assert len(a) == len(b), (a, b)
        for x, y in zip(a, b, strict=True):
            if x != y:
                assert name in ("beta", "keys-colon"), (a, b)
                assert float(x) == pytest.approx(float(y), abs=0.00101)


@pytest.mark.parametrize("name", [n for n in PLAIN if n != "psf-images"])
def test_the_log_is_irafs(here, name):
    result, ours = _run(name)
    _same(ours, GOLD[name]["log"], name)
    for warning in GOLD[name].get("warned", []):
        said = warning.split(": ", 1)[1].rstrip(".")
        assert any(said in str(w) for w in result.warnings)


def test_a_star_in_images_with_no_focus_is_averaged(here):
    """IRAF's qsort says which of its images gives the mean star's place; here the first."""
    place = re.compile(r"Average star @ \(.*?\)")
    ours, theirs = _run("psf-images")[1], GOLD["psf-images"]["log"]
    _same([place.sub("", x) for x in ours], [place.sub("", x) for x in theirs], "")
    assert "Average star @ (41.31, 38.70): FWHM=4.99, m=0.44" in ours


@pytest.fixture
def sessions(here, monkeypatch):
    def go(name):
        Path("graph.cur").write_text(CASES[name][4], encoding="utf-8")
        pages, said = [], []
        draw, press = starfocusplot.Session._draw, starfocusplot.Session.key

        def _draw(self):
            # IRAF ends every profile where the last one measured ends.
            for star in self.sizes.all:
                star.last = min(star.last, self.sizes.all[-1].last)
            draw(self)
            pages.append((self.shown, self.page, self))

        def key(self, *args):
            press(self, *args)
            said.append(self.said.replace(".fits", ""))

        monkeypatch.setattr(starfocusplot.Session, "_draw", _draw)
        monkeypatch.setattr(starfocusplot.Session, "key", key)
        result, log = _run(name, graphcur="graph.cur", device="last.svg")
        assert [Path(p).name for p in result.outputs] == ["last.svg"]
        return log, pages, said
    return go


NUMBER = re.compile(r"-?\d*\.?\d*([eE][-+]?\d+)?")


@pytest.mark.parametrize("name", SESSIONS)
def test_the_keys_and_the_graphs_are_irafs(sessions, name):
    log, pages, said = sessions(name)
    gold = GOLD[name]
    _same(log, gold["log"], name)
    for line in gold["said"]:
        if "Delete" not in line:
            assert line in said
    assert len(pages) == len(gold["frames"])
    for n, ((shown, page, _), frame) in enumerate(zip(pages, gold["frames"], strict=True)):
        ours = Counter(i.text.replace(".fits", "") for i in page.items if i.kind == "text"
                       and not i.text.startswith("harwood"))
        theirs = Counter(frame["text"])
        for text in (ours - theirs) + (theirs - ours):
            # With the first star left out IRAF counts no images, and says less.
            assert (NUMBER.fullmatch(text) or name == "keys-psf"
                    and text.endswith("verage FWHM of 3.85")), (n, text)
        start, first = STARTS[name, n]
        points = POINTS[start:start + frame["size"]]
        marks = [(kind, *MARKS[first + k]) for k, kind in enumerate(frame["marks"])]
        by_level = page.graphs[11][0] if 11 in page.graphs else None
        for item in page.items:
            if item.kind != "line" or item.clip is None or item.clip == by_level:
                continue
            x, y = item.x * 32767, item.y * 32767
            x1, x2, y1, y2 = (np.array(item.clip) * 32767).tolist()
            if item.x.size == 5:
                if (np.nanmin(x) < x1 + 1 or np.nanmax(x) > x2 - 1 or np.nanmin(y) < y1 + 1
                        or np.nanmax(y) > y2 - 1):
                    continue
                kind = "plus" if abs(x[0] - x[1]) < 1 else "cross"
                at = (np.nanmin(x) + np.nanmax(x)) / 2, (np.nanmin(y) + np.nanmax(y)) / 2
                size = np.nanmax(x) - np.nanmin(x)
                assert min(max(abs(a - at[0]), abs(b - at[1])) for k, a, b, w, _ in marks
                           if k == kind and abs(w / size - 1) < 0.08) <= 5, (n, kind, at)
            elif item.x.size == 50:
                if x.min() > x1 + 1 and x.max() < x2 - 1:
                    assert np.abs(points[:, 0] - x.min()).min() <= 4
                    assert np.abs(points[:, 0] - x.max()).min() <= 4
            elif item.x.size != 17:
                inside = (x > x1 + 4) & (x < x2 - 4) & (y > y1 + 4) & (y < y2 - 4)
                far = [np.abs(points - p).max(1).min()
                       for p in zip(x[inside], y[inside], strict=True)]
                # Past 20 the gaussian's exponent makes IRAF's enclosed flux 0, not 1.
                loose = name == "keys-colon" and item.color == 2
                assert not far or max(far) <= (40 if loose else 5), (n, shown)


def test_the_fwhm_by_level_is_irafs_where_iraf_has_it(sessions):
    """On 64 bits IRAF's graph goes 4 bytes at a time over numbers 8 apart: value, 0, value,
    0... and stops half way. The nine it does draw are harwood's."""
    _, pages, _ = sessions("keys-single")
    session = pages[0][2]
    ours = session.current.fwhms[1:10]
    low, high = -0.05 * ours.max(), max(1.05 * ours.max(), 1.1 * session.current.width)
    start, _ = STARTS["keys-single", 0]
    points = POINTS[start:start + GOLD["keys-single"]["frames"][0]["size"]]
    port = session.page.graphs[11][0]
    for k, value in enumerate(ours):
        x = (port[0] + (0.1 + 0.1 * k) * (port[1] - port[0])) * 32767
        y = (port[2] + (value - low) / (high - low) * (port[3] - port[2])) * 32767
        assert np.abs(points - (x, y)).max(1).min() <= 4


def _session(sizes=None, **more):
    """The field's session, to press keys on."""
    made = []
    start = starfocusplot.Session.__init__
    patch = pytest.MonkeyPatch()
    patch.setattr(starfocusplot.Session, "__init__",
                  lambda self, *a: (start(self, *a), made.append(self))[0])
    try:
        _run("one-image", device="x.svg", **more)
    finally:
        patch.undo()
    return made[-1]


def test_a_level_a_scale_and_a_size_go_together(here):
    """In IRAF :level does not touch the radius shown, and :scale leaves the other sizes."""
    session = _session()
    star = session.current
    before = star.r, star.gfwhm
    session.key(":", command="scale 0.5")
    session.key(":", command="size gf")
    assert star.width == pytest.approx(before[1] / 2)
    session.key(":", command="size radius")
    assert star.width == pytest.approx(before[0] / 2)
    session.key(":", command="level 80")
    assert star.width > 1.3 * before[0] / 2 and "80% enclosed" in session.sizes.title()


def test_what_the_colon_does_not_know(here):
    session = _session()
    for command, said in (("nothing", "Unrecognized"), ("size wide", "Invalid size"),
                          ("scale 0", "cannot be"), ("level x", "not a number"),
                          ("radius 30", "stay as they are"), ("s", "Unrecognized")):
        session.key(":", command=command)
        assert said in session.said
    session.key(":", command="show")
    assert "Ellip" in session.said
    session.key(":", command="show log.txt")
    assert "Ellip" in Path("log.txt").read_text(encoding="utf-8")


def test_something_always_stays(here):
    session = _session()
    for _ in range(12):
        session.key("x", 0, 0, 1)
        session.key("s")
    assert len(session.sizes.kept()) == 1 and "stays" in session.said
    session.key("u")
    assert len(session.sizes.kept()) == 6


def test_the_step_goes_from_image_to_image(here):
    """As the help says; IRAF gives them all the first focus."""
    result = _run("field", focus="3000", fstep="50")[0]
    assert sorted({r["focus"] for r in result.data["rows"]}) == list(range(3000, 3301, 50))
    assert result.data["focus"] == pytest.approx(3144.03, abs=0.01)


def test_what_cannot_be_measured_is_said_and_left(here):
    Path("bad.cur").write_text("30 31\n60 20\n0 0 1 q\n", encoding="utf-8")
    from astropy.io import fits

    data = np.zeros((60, 80), "f4")
    data[26:36, 26:36] = 100
    fits.writeto("flat.fits", data, overwrite=True)
    result = get_task("psfmeasure").run(images=["flat.fits"], imagecur="bad.cur", logfile="",
                                        interactive=False)
    assert len(result.data["rows"]) == 1 and "not measured" in result.warnings[0].fix
    for given, why in (({"imagecur": "none.cur"}, "does not exist"),
                       ({"focus": "1,2"}, "ended prematurely"), ({"focus": "nokey"}, "NOKEY"),
                       ({"nexposures": "nokey"}, "NOKEY")):
        with pytest.raises(Exception, match=why):
            _run("field", **given)


def test_the_log_is_added_to_the_file(here, tmp_path):
    log = tmp_path / "log"
    for _ in range(2):
        result = _run("psf", logfile=str(log))[0]
    assert log.read_text(encoding="utf-8").count("harwood") == 2 and log in result.outputs


def test_the_parabola():
    assert psfmeasure.parabola([1, 2, 3], [2, 1, 2]) == pytest.approx((2, 1))


def test_the_stars_are_marked_in_the_window(here, monkeypatch):
    """m and g under the cursor, q to the next image, and the graphs in a tab."""
    pytest.importorskip("PySide6")
    from harwood.core import display
    from harwood.viewer import page_panel

    class Window:
        key_hook = colon_hook = None
        said: list = []

        def __init__(self):
            self.examine_done = self

        def emit(self):
            self.over = True

        def log(self, text):
            self.said.append(text)

        def wait_for_examine(self):
            self.over = False
            for key, x, y in (("?", 0, 0), ("m", 41, 39), ("g", 98, 91), ("w", 1, 1),
                              ("q", 0, 0)):
                assert not self.over
                assert self.key_hook(key, x, y) is (key != "w")
            assert self.over
            self.colon_hook(":show")

    class Screen:
        window = Window()
        shown: list = []

        def show(self, data, header, name="", frame=1):
            self.shown.append(name)

    screen, opened = Screen(), []
    monkeypatch.setattr(display, "get", lambda *a: screen)
    monkeypatch.setattr(display, "_autodetect", lambda: "native")
    monkeypatch.setattr(page_panel, "run",
                        lambda session, keys, title: opened.append((title, session.shown)))
    result = get_task("starfocus").run(images=["r3", "r4"], focus="telfocus", logfile="")
    assert screen.shown == ["r3.fits"] and len(result.data["rows"]) == 4
    assert opened == [("starfocus", "z"), ("starfocus", "f")]
    assert any("FWHM=" in s for s in screen.window.said)
    assert any("Ellip" in s for s in screen.window.said)


def test_the_tab_takes_the_colon(here):
    pytest.importorskip("PySide6")
    from PySide6 import QtWidgets

    from harwood.viewer import page_panel

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    session = _session()
    panel = page_panel.PagePanel(session, starfocusplot.help_of("starfocus"))
    panel.resize(900, 700)
    for key in "abefgmptzs":
        panel.key(key)
        app.processEvents()
        assert not panel.canvas.grab().toImage().isNull()
    panel.key(":")
    panel.colon.setText("size gfwhm")
    panel._command()
    assert session.sizes.size == "GFWHM"
    panel.key(":")
    panel.colon.setText(":level")
    panel._command()
    assert panel.status.text() == "level 0.5"
    assert "b" not in dict(starfocusplot.help_of("psfmeasure"))


def test_a_file_of_places_may_name_its_columns_or_be_refused(tmp_path, monkeypatch):
    from harwood.tasks.focus import _Run

    monkeypatch.chdir(tmp_path)
    task = _Run("psfmeasure", None, None, "")
    Path("a.cur").write_text("# three\nx y\n10 20\n30.5 40 1 g\n", encoding="utf-8")
    assert [r[:2] + (r[3],) for r in task._reads("a.cur")] == [(10, 20, "m"), (30.5, 40, "g")]
    Path("b.cur").write_text("id x\n1 38.9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="b.cur"):
        task._reads("b.cur")


def test_a_neighbour_in_the_second_measure_is_told(tmp_path, monkeypatch):
    from astropy.io import fits

    monkeypatch.chdir(tmp_path)
    j, i = np.mgrid[1:101, 1:101]
    sky = np.random.default_rng(3).normal(100, 3, (100, 100))
    for x, y in ((50, 50), (56, 55)):
        sky += 9000 * np.exp(-((i - x) ** 2 + (j - y) ** 2) / (2 * 1.24 ** 2))
    fits.writeto("a.fits", sky.astype("f4"))
    Path("a.cur").write_text("50 50\n", encoding="utf-8")

    def run(iterations):
        return get_task("psfmeasure").run(images=["a.fits"], imagecur="a.cur", logfile="",
                                          interactive=False, iterations=iterations)

    twice, once = run(2), run(1)
    assert any("was measured at" in w.message for w in twice.warnings)
    assert not any("was measured at" in w.message for w in once.warnings)
    assert once.data["rows"][0]["size"] == pytest.approx(2.92, abs=0.05)
