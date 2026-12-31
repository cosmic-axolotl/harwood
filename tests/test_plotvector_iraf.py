"""pcol, pcols, prow, prows, pvector, phistogram, pradprof and velvect against IRAF 2.18's:
what they list and write, the window and transforms of the frame, its texts, and every point
of every line and mark as GKI has it, from the metacode.

tests/data/iraf_plot2 holds the inputs (pv_inputs.py), the cases (pv_cases.py) and what IRAF
did (run.py, pv_collect.py -> plot2.json).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import graph as graphmod
from harwood.core.registry import get_task
from harwood.tasks import plotvector as tasks

HERE = Path(__file__).parent / "data" / "iraf_plot2"
GOLD = json.loads((HERE / "plot2.json").read_text(encoding="utf-8"))
for folder in (HERE, HERE.parent / "iraf_graph"):
    sys.path.insert(0, str(folder))
from gr_gki import Gio  # noqa: E402
from pv_cases import CASES  # noqa: E402
from pv_inputs import write  # noqa: E402

YES = {"yes": True, "no": False, "INDEF": None}
TRANSFORMS = {"linear": 0, "log": 1, "elog": 2}
SZMARKER1, ASPECT = np.float32(0.0294) / np.float32(4.0), np.float32(0.77)
POSITIONAL = {"pcol": ["image", "col"], "pcols": ["image", "col1", "col2"],
              "prow": ["image", "row"], "prows": ["image", "row1", "row2"],
              "pvector": ["image", "x1", "y1", "x2", "y2"], "phistogram": ["input"],
              "pradprof": ["input", "xinit", "yinit"], "velvect": ["u_image", "v_image"]}
#: IRAF takes the azimuth from the pixel to the centre; see core/plotvector.py.
AZIMUTH = ["pr_az", "pr_az_other", "pr_az_full"]
LISTED = [c for c in CASES if CASES[c][1] and GOLD[c]["out"]]


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("plot2")
    write(folder)
    return folder


def _params(case, **more):
    task, operands, params = CASES[case]
    given = dict(zip(POSITIONAL[task], operands, strict=False))
    given.update({k: YES.get(v, v) if isinstance(v, str) else v for k, v in params.items()})
    if task == "pradprof":
        given["input"] = given["input"].split(",")
    return task, {**given, **more}


def _run(case, inputs, tmp_path, monkeypatch, **more):
    """The task's result and the Plot it drew."""
    monkeypatch.chdir(inputs)
    drawn = []
    shown = tasks._shown
    monkeypatch.setattr(tasks, "_shown",
                        lambda plot, *a, **k: drawn.append(plot) or shown(plot, *a, **k))
    task, params = _params(case, **more)
    result = get_task(task).run(**params, device=str(tmp_path / "plot.svg"))
    return result, drawn[0] if drawn else None


@pytest.mark.parametrize("case", [c for c in LISTED if c not in AZIMUTH])
def test_the_lists_are_iraf_s(case, inputs, tmp_path, monkeypatch):
    result, _ = _run(case, inputs, tmp_path, monkeypatch)
    assert "\n".join(result.stdout) + "\n" == GOLD[case]["out"]


FRAMES = [c for c in CASES if "frame" in GOLD[c] and CASES[c][0] != "velvect"]


@pytest.mark.parametrize("case", FRAMES)
def test_every_point_is_iraf_s(case, inputs, tmp_path, monkeypatch):
    _, plot = _run(case, inputs, tmp_path, monkeypatch)
    frame = GOLD[case]["frame"]
    assert list(plot.window) == pytest.approx(frame["window"][:4], rel=2e-7, abs=1e-30)
    assert [TRANSFORMS[plot.xtran], TRANSFORMS[plot.ytran]] == frame["transforms"]
    if plot.viewport is not None and case != "ph_round":
        assert list(plot.viewport) == pytest.approx(frame["window"][4:], abs=1e-6)
    labels = [] if case == "ph_round" else [plot.xlabel, plot.ylabel]       # no ticklabels
    for text in (*plot.title_lines, *labels):
        if plot.box and text.strip() and not text.startswith("harwood "):
            assert text.strip() in [t.strip() for t in frame["text"]]
    theirs = [d[:4] for d in frame["drawn"] if d[4] == len(frame["text"])
              and (d[0] == "marker" or d[5] == 100)]
    ours = Gio(frame, SZMARKER1, ASPECT).strokes(plot.strokes)
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs, strict=True):
        assert a[:3] == b[:3] or a[0] == b[0] == "marker"
        assert a[3] == b[3]


def _pixels(lines):
    return [line for line in lines if not line.startswith("#")]


def test_the_azimuth_goes_from_the_centre_to_the_pixel(inputs, tmp_path, monkeypatch):
    # what IRAF lists from 20 to 100 degrees is on the other side, from 200 to 280
    for ours, theirs in (("pr_az", "pr_az_other"), ("pr_az_other", "pr_az")):
        result, _ = _run(ours, inputs, tmp_path, monkeypatch)
        assert _pixels(result.stdout) == _pixels(GOLD[theirs]["out"].splitlines())
        monkeypatch.undo()


def test_a_whole_turn_is_a_whole_turn(inputs, tmp_path, monkeypatch):
    # from -180 to 180 IRAF takes the first half only
    result, _ = _run("pr_az_full", inputs, tmp_path, monkeypatch)
    whole, _ = _run("pr_az_full", inputs, tmp_path, monkeypatch, az1=0, az2=360)
    assert _pixels(result.stdout) == _pixels(whole.stdout)
    theirs = _pixels(GOLD["pr_az_full"]["out"].splitlines())
    assert len(theirs) < len(_pixels(result.stdout))
    assert set(theirs) <= set(result.stdout)


@pytest.mark.parametrize("limits", [(-40, 30), (320, 390), (-760, -690)])
def test_azimuths_through_zero(limits, inputs, tmp_path, monkeypatch):
    # up to 0 and from 0 are 70 degrees of 360, and the pixels at 0 are in both halves
    result, _ = _run("pr_az", inputs, tmp_path, monkeypatch, az1=limits[0], az2=limits[1])
    first, _ = _run("pr_az", inputs, tmp_path, monkeypatch, az1=-40, az2=0)
    second, _ = _run("pr_az", inputs, tmp_path, monkeypatch, az1=0, az2=30)
    assert set(_pixels(result.stdout)) == set(_pixels(first.stdout) + _pixels(second.stdout))


def test_pvector_writes_iraf_s_text(inputs, tmp_path, monkeypatch):
    target = tmp_path / "vec.txt"
    for times in (1, 2):                # it is added to a file that exists, as in IRAF
        _run("pvector_text", inputs, tmp_path, monkeypatch, vec_output=str(target))
        assert target.read_text(encoding="utf-8") == GOLD["pvector_text"]["vector"] * times


def test_pvector_writes_iraf_s_image(inputs, tmp_path, monkeypatch):
    target = tmp_path / "vec.fits"
    _run("pvector_image", inputs, tmp_path, monkeypatch, vec_output=str(target))
    data, header = fits.getdata(target, header=True)
    assert data.tolist() == GOLD["pvector_image"]["image"]["data"]
    # IRAF's card has the ends as x1,x2 to y1,y2
    assert GOLD["pvector_image"]["image"]["VSLICE"].split(": ")[1] == (
        "vector 5.0,25.0 to 4.0,14.0  width")
    assert header["VSLICE"] == "frame.fits: vector 5.0,4.0 to 25.0,14.0  width: 3"
    assert "CD1_1" not in header and header["OBJECT"] == "a frame"
    with pytest.raises(FileExistsError):
        _run("pvector_image", inputs, tmp_path, monkeypatch, vec_output=str(target))


def test_project_goes_on_past_the_edge(inputs, tmp_path, monkeypatch):
    # IRAF stops: "Pixel subscript out of bounds"
    assert "out of bounds" in GOLD["pvector_project"]["err"]
    result, _ = _run("pvector_project", inputs, tmp_path, monkeypatch)
    assert np.isfinite([p["y"] for p in result.data["points"]]).all()


FIELDS = [c for c in CASES if CASES[c][0] == "velvect" and "frame" in GOLD[c]]


@pytest.mark.parametrize("case", FIELDS)
def test_velvect_draws_iraf_s_metacode(case, inputs, tmp_path, monkeypatch):
    from harwood.core import images, velvect

    monkeypatch.chdir(inputs)
    u, v = (images.read(name)[0] for name in CASES[case][1])
    drawing = velvect.velvect(u, v)
    frame = GOLD[case]["frame"]
    assert [[list(q) for q in line] for line in drawing.lines] == [
        line[3] for line in frame["drawn"]]
    assert [t[2] for t in drawing.texts] == frame["text"][1:]


def test_velvect_s_words_are_by_the_arrow(inputs, tmp_path, monkeypatch):
    # IRAF writes them in the corner of the page, one over the other
    assert GOLD["vv"]["frame"]["at"][1:] == [[0, 320], [0, 0]]
    from harwood.core import images, velvect

    monkeypatch.chdir(inputs)
    drawing = velvect.velvect(*(images.read(n)[0] for n in ("u.fits", "v.fits")))
    for x, y, *_ in drawing.texts:
        assert 28768 < x < 28768 + drawing.length and abs(y - 608) < 400


@pytest.mark.parametrize("case, words", [
    ("pcol_out", "column 99 is outside"), ("prow_out", "row 21 is outside"),
    ("vv_sizes", "must be same size")])
def test_what_iraf_refuses(case, words, inputs, tmp_path, monkeypatch):
    assert "ERROR" in GOLD[case]["err"]
    with pytest.raises(Exception, match=words):
        _run(case, inputs, tmp_path, monkeypatch)


def test_what_iraf_warns_of(inputs, tmp_path, monkeypatch):
    result, plot = _run("ph_flat", inputs, tmp_path, monkeypatch)
    assert "has no data range" in GOLD["ph_flat"]["err"] and plot is None
    assert "no data range" in str(result.warnings[0])
    result, _ = _run("pcol_badmark", inputs, tmp_path, monkeypatch)
    assert GOLD["pcol_badmark"]["err"].strip() in str(result.warnings[0])


def test_append_draws_in_the_last_graph_s_axes(inputs, tmp_path, monkeypatch):
    _run("prow", inputs, tmp_path, monkeypatch)
    before = graphmod.last()
    _run("prows", inputs, tmp_path, monkeypatch, append=True)
    after = graphmod.last()
    assert after.window == before.window and after.title == before.title


@pytest.mark.parametrize("params, words", [
    ({"input": ["star.fits"], "xinit": 300, "yinit": 5}, "outside the image"),
    ({"input": ["flat0.fits"], "xinit": 3, "yinit": 3}, "nothing above the sky"),
    ({"input": ["star.fits"], "xinit": 20, "yinit": 17, "az1": 3, "az2": 3.0,
      "radius": 1.5}, "no pixel between")])
def test_pradprof_says_why_there_is_no_profile(params, words, inputs, monkeypatch):
    monkeypatch.chdir(inputs)
    with pytest.raises(Exception, match=words):
        get_task("pradprof").run(**params, list=True)


def test_the_elog_axis_is_labelled_with_the_values():
    # 0, 10, 100, 1000 as IRAF, and not elog's own 0, 1, 2, 3
    from harwood.core.graph import elog_ticks

    assert elog_ticks(0, 3.2) == [(0, 0), (1, 10), (2, 100), (3, 1000)]
    assert elog_ticks(-2, 1) == [(-2, -100), (-1, -10), (0, 0), (1, 10)]
    assert [v for _, v in elog_ticks(0.1, 0.6)] == [1, 2, 3, 4, 5, 6]


def test_velvect_over_a_contour_is_in_its_pixels(inputs, tmp_path, monkeypatch):
    monkeypatch.chdir(inputs)
    get_task("contour").run(image="u.fits", device=str(tmp_path / "c.svg"))
    curves = len(graphmod.last().curves)
    get_task("velvect").run(u_image="u.fits", v_image="v.fits", append=True,
                            device=str(tmp_path / "v.svg"))
    g = graphmod.last()
    assert len(g.curves) == curves + 1
    x, y = (np.asarray(v) for v in g.curves[-1])
    x1, x2, y1, y2 = g.window
    assert (x1, x2, y1, y2) == pytest.approx((1, 12, 1, 10), abs=0.6)
    # the arrows, whose tails are on the pixels, and neither the frame nor the key
    tails = np.flatnonzero(np.isnan(np.r_[np.nan, x[:-1]]))
    whole = [i for i in tails if abs(x[i] - round(x[i])) < 1e-3
             and abs(y[i] - round(y[i])) < 1e-3]
    assert len(whole) >= 100
    assert np.nanmin(y) > 0.9 and np.nanmax(y) < 10.1
