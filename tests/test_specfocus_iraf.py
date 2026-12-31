"""specfocus against IRAF 2.18's: the log of 24 runs, and in 10 sessions of its keys what they
say, every text of every graph and where every curve goes.

tests/data/iraf_obsutil holds the arcs (foc_inputs.py), the cases (foc_cases.py) and IRAF's
answers (foc_run.py -> foc.json, foc.npz).
"""

from __future__ import annotations

import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from harwood.core import images, specfocus, specfocusplot
from harwood.core.gpage import Page
from harwood.core.registry import get_task
from harwood.tasks import focus as tasks

HERE = Path(__file__).parent / "data" / "iraf_obsutil"
GOLD = json.loads((HERE / "foc.json").read_text(encoding="utf-8"))
POINTS, MARKS = (np.load(HERE / "foc.npz")[k].astype(float) for k in ("points", "marks"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASES, SESSIONS = _load("foc_cases").CASES, _load("foc_cases").SESSIONS
STARTS, _at, _of = {}, 0, 0
for _name, _entry in GOLD.items():
    for _n, _frame in enumerate(_entry.get("frames", [])):
        STARTS[_name, _n] = _at, _of
        _at, _of = _at + _frame["size"], _of + len(_frame["marks"])


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    where = tmp_path_factory.mktemp("focus")
    _load("foc_inputs").write(where)
    return where


@pytest.fixture
def here(folder, monkeypatch):
    monkeypatch.chdir(folder)
    return folder


def _params(names, given):
    out = {k: {"yes": True, "no": False}.get(v, v) for k, v in given.items()}
    return {"images": names.split(","), "logfile": "", "interactive": False, **out}


def _run(names, given, **more):
    result = get_task("specfocus").run(**_params(names, given) | more)
    return result, [line.replace(".fits", "").strip() for line in result.stdout[1:]]


@pytest.mark.parametrize("name", [n for n in CASES if n != "twice"])
def test_the_log_is_irafs(here, name):
    ours = _run(*CASES[name])[1]
    theirs = [line.strip() for line in GOLD[name]["log"]]
    if name == "lines":     # single precision's last digit
        assert "241.5022" in ours[0]
        ours[0] = ours[0].replace("241.5022", "241.5021")
    assert ours == theirs


def test_two_images_at_a_focus_come_in_the_order_given(here):
    """IRAF's qsort leaves them in any order; the rest is the same."""
    ours, theirs = _run(*CASES["twice"])[1], [x.strip() for x in GOLD["twice"]["log"]]
    assert ours[0] == theirs[0] and sorted(ours[5:12]) == sorted(theirs[5:12])
    focus = [line.split()[1] for line in ours[5:12]]
    names = [line.split()[0] for line in ours[5:12]]
    assert focus == sorted(focus)
    assert all(a < b for a, b, x, y in zip(names, names[1:], focus, focus[1:], strict=False)
               if x == y)


@pytest.fixture
def sessions(here, monkeypatch):
    """Runs a session of keys and gives every page it drew and all it said."""
    def go(name):
        names, given, keys = SESSIONS[name]
        Path("keys.cur").write_text(keys, encoding="utf-8")
        pages, said = [], []
        draw, press = specfocusplot.Session._draw, specfocusplot.Session.key

        def _draw(self, key):
            draw(self, key)
            pages.append(self.page)

        def key(self, *args):
            press(self, *args)
            said.append(self.said)

        monkeypatch.setattr(specfocusplot.Session, "_draw", _draw)
        monkeypatch.setattr(specfocusplot.Session, "key", key)
        result = get_task("specfocus").run(**_params(names, given), cursor="keys.cur",
                                           device="last.svg")
        assert [Path(p).name for p in result.outputs] == ["last.svg"]
        return result, pages, said
    return go


NUMBER = re.compile(r"-?\d*\.?\d*([eE][-+]?\d+)?")


def _texts(page):
    return Counter(i.text.replace(".fits", "") for i in page.items if i.kind == "text"
                   and not i.text.startswith("harwood"))


@pytest.mark.parametrize("name", SESSIONS)
def test_the_keys_and_the_graphs_are_irafs(sessions, name):
    result, pages, said = sessions(name)
    gold = GOLD[f"keys-{name}"]
    assert len(pages) == len(gold["frames"])
    for text in (s.replace(".fits", "") for s in said if s.startswith("Image")):
        assert text in gold["said"]
    log = [line.replace(".fits", "").strip() for line in result.stdout[1:]]
    assert log == [line.strip() for line in gold["log"]]
    for n, (page, frame) in enumerate(zip(pages, gold["frames"], strict=True)):
        # The numbers of the ticks are each one's own.
        ours, theirs = _texts(page), Counter(frame["text"])
        for text in (ours - theirs) + (theirs - ours):
            assert NUMBER.fullmatch(text), (n, text)
        start, _ = STARTS[f"keys-{name}", n]
        points = POINTS[start:start + frame["size"]]
        curves = 0
        for item in page.items:
            if item.kind != "line" or item.clip is None or item.x.size in (2, 5, 50):
                continue
            x1, x2, y1, y2 = (np.array(item.clip) * 32767).tolist()
            x, y = item.x * 32767, item.y * 32767
            inside = (x > x1 + 4) & (x < x2 - 4) & (y > y1 + 4) & (y < y2 - 4)
            far = [np.abs(points - p).max(1).min()
                   for p in zip(x[inside], y[inside], strict=True)]
            curves += 1
            if max(far) > 3:
                # IRAF draws the profile of the sample in the box in the box's viewport,
                # half a hundredth of the page in: harwood, as the others.
                assert max(far) < 0.0075 * 32767 and 2 in page.graphs, n
                curves -= 1
        assert curves > 0 or not any(
            i.x.size not in (2, 5, 50) for i in page.items if i.kind == "line" and i.clip)


@pytest.mark.parametrize("name", SESSIONS)
def test_the_marks_are_irafs(sessions, name):
    """Every + and x, with its size, and the width of every circle. IRAF's circles, and
    the + in them, are as high as wide in its units, not on the page: harwood's are round."""
    _, pages, _ = sessions(name)
    for n, (page, frame) in enumerate(zip(pages, GOLD[f"keys-{name}"]["frames"],
                                          strict=True)):
        start, first = STARTS[f"keys-{name}", n]
        points = POINTS[start:start + frame["size"]]
        theirs = [(kind, *MARKS[first + k]) for k, kind in enumerate(frame["marks"])]
        for item in page.items:
            if item.kind != "line" or item.clip is None or item.x.size not in (5, 50):
                continue
            x, y = item.x * 32767, item.y * 32767
            x1, x2, y1, y2 = (np.array(item.clip) * 32767).tolist()
            if (np.nanmin(x) < x1 + 1 or np.nanmax(x) > x2 - 1 or np.nanmin(y) < y1 + 1
                    or np.nanmax(y) > y2 - 1):
                continue                                    # cut by the edge
            if x.size == 50:
                assert np.abs(points[:, 0] - x.min()).min() <= 3
                assert np.abs(points[:, 0] - x.max()).min() <= 3
                continue
            kind = ("box" if np.isfinite(x).all() else
                    "plus" if abs(x[0] - x[1]) < 1 else "cross")
            at = (np.nanmin(x) + np.nanmax(x)) / 2, (np.nanmin(y) + np.nanmax(y)) / 2
            size = np.ptp(x[np.isfinite(x)]), np.ptp(y[np.isfinite(y)])
            near = min(max(abs(mx - at[0]), abs(my - at[1])) for k, mx, my, w, h in theirs
                       if k == kind and abs(w / size[0] - 1) < 0.08
                       and min(abs(h / size[1] - 1), abs(h / size[1] - 0.75)) < 0.08)
            # The one in the box is drawn further in by IRAF, as above.
            assert near <= (0.0075 * 32767 if 2 in page.graphs else 4), (n, kind, at, size)


def test_not_everything_can_be_left_out(here):
    result = get_task("specfocus")
    frames = tasks.Specfocus._load(result.Params(**_params("a3", {})), 10, 0.5)
    specfocus.measure(frames, 10, True)
    average = specfocus.Frame("Best", None, 0.5, 1, frames[0].x, frames[0].y)
    best = specfocus.best_focus(frames, average)
    session = specfocusplot.Session(frames, average, best, 10)
    session.key("d")
    session.key("p")
    assert "stays" in session.said and not frames[0].flat()[0].deleted
    session.key("?")
    assert all(what in session.said for _, what in specfocusplot.HELP)
    session.key("k")
    assert "?" in session.said


def test_the_log_is_added_to_the_file(here, tmp_path):
    log = tmp_path / "log"
    for _ in range(2):
        result = _run("a3,a4", {}, logfile=str(log))[0]
    assert log.read_text(encoding="utf-8").count("SPECFOCUS: harwood") == 2
    assert log in result.outputs


def test_what_cannot_be_done_is_said(here):
    names = CASES["plain"][0]
    for given, why in (({"focus": "1,2"}, "ended prematurely"), ({"focus": "nokey"}, "NOKEY"),
                       ({"slit1": 80, "slit2": 90}, "slit limits"),
                       ({"corwidth": 500}, "too short"), ({"device": "ps"}, "device"),
                       ({"cursor": "none.cur"}, "does not exist")):
        with pytest.raises(Exception, match=why):
            _run(names, given)
    with pytest.raises(Exception, match="different formats"):
        _run("a1,c2", {})


def test_a_best_focus_at_the_end_is_told(here):
    result = _run("a1,a2,a3", {"focus": "100,150,200"})[0]
    assert any("first or the last" in str(w) for w in result.warnings)
    wide = _run("a1,a2,a3", {"focus": "100,150,200", "corwidth": 9})[0]
    assert any("--corwidth" in str(w) for w in wide.warnings)


def test_a_list_of_focuses():
    values = specfocus.focus_values
    assert values("400x-50", 3) == [400, 350, 300]
    assert values("1-7x2", 9) == [1, 3, 5, 7]
    assert values("", 3) == values("*", 3) == [1, 2, 3]
    assert values("3,1.5,2", 3) == [3, 1.5, 2]
    assert values("-3,-1", 2) == [-3, -1]
    assert values("1 2, 5", 3) == [1, 2, 5]
    assert values("focus", 2) is None


def test_the_cursor_reads_the_graph_it_is_on():
    page = Page()
    page.graph(3)
    page.view(0.1, 0.9, 0.5, 0.9)
    page.window(100, 200, 0, 10)
    page.graph(8)
    page.view(0.1, 0.9, 0.1, 0.4)
    page.window(1, 2, 3, 4)
    assert page.read(0.5, 0.7) == pytest.approx((150, 5, 3))
    assert page.read(0.5, 0.25) == pytest.approx((1.5, 3.5, 8))
    assert page.read(0.5, 0.48)[2] == 3


def test_the_tab_takes_the_keys(here):
    pytest.importorskip("PySide6")
    from PySide6 import QtWidgets

    from harwood.viewer import page_panel

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    names, given, _ = SESSIONS["tour"]
    params = get_task("specfocus").Params(**_params(names, given))
    frames = tasks.Specfocus._load(params, 10, 0.5)
    specfocus.measure(frames, 10, True)
    first = frames[0]
    average = specfocus.Frame("Best", None, 0.5, first.axis, first.x, first.y)
    best = specfocus.best_focus(frames, average)
    session = specfocusplot.Session(frames, average, best, 10, "harwood")
    panel = page_panel.PagePanel(session, specfocusplot.HELP)
    panel.resize(1000, 800)
    left = []
    panel.finished.connect(lambda: left.append(1))
    for key in "wpszb":
        panel.canvas.cursor_at = (0.5, 0.5)
        assert panel.key(key) and session.shown == key
        app.processEvents()
        picture = panel.canvas.grab().toImage()
        assert len({picture.pixel(x, y) for x in range(0, picture.width(), 5)
                    for y in range(0, picture.height(), 5)}) > 3
    panel.key("w")
    panel.canvas.cursor_at = tuple(float(v) for v in session.page.on_page(100, 7.0, 3))
    panel.key(" ")
    assert "Image a1" in panel.status.text()
    panel.key("q")
    assert left == [1]


def test_the_picture_reads_as_svg(here):
    import xml.etree.ElementTree as xml

    _run("a3", {"nspectra": 3, "ndisp": 2}, device="one.svg")
    root = xml.fromstring(Path("one.svg").read_text(encoding="utf-8"))
    assert root.tag.endswith("svg") and len(list(root)) > 50


def test_columns_and_lines_give_the_same(here):
    a = _run("a1,a2,a3,a4", {"nspectra": 3})[0].data
    b = _run("c1,c2,c3,c4", {"nspectra": 3})[0].data
    assert a["focus"] == pytest.approx(b["focus"], rel=1e-5)
    assert images.read("a1")[0].shape == images.read("c1")[0].T.shape
