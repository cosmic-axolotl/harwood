"""XStarFinder's tab: the session under it (core/starfinder/session.py), which makes the
commands and takes what they write, and the panel, driven without a screen on the synthetic
field of tests/data/gdl_starfinder -- through the window's own prompt."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from harwood.core.starfinder.session import NotYet, Session

GOLD = np.load(Path(__file__).parent / "data" / "gdl_starfinder" / "starfinder.npz")
XS, YS = GOLD["psf_extract2.in.xs"] + 1, GOLD["psf_extract2.in.ys"] + 1
UPPER = float(GOLD["psf_extract2.in.up"])


@pytest.fixture
def field(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fits.writeto("field.fits", GOLD["input.image"])
    fits.writeto("psf.fits", GOLD["input.psf"])
    return tmp_path


@pytest.fixture
def session(field):
    return Session(field / "field.fits", field / "out")


def _found(session):
    """The stars as if starfinder had found them."""
    session.folder.mkdir(exist_ok=True)
    table = session.folder / "field.sf1.ecsv"
    Table({"x": [50.0, 90.0], "y": [40.0, 70.0], "flux": [1e4, 2e3]}).write(table)
    session.table, session.fitted_psf = table, Path("psf.fits").absolute()
    session.background = Path("psf.fits").absolute()


# ------------------------------------------------------------------ the session

def test_a_click_goes_to_the_maximum_and_a_second_one_lets_go(session):
    x, y = int(XS[2]), int(YS[2])
    assert session.pick("psf", x + 2, y - 2)
    assert session.picks["psf"] == [(x, y)]
    assert not session.pick("psf", x + 1, y + 1)        # near it: let go
    assert session.picks["psf"] == []
    assert not session.pick("psf", -20, 5)              # off the image: nothing


def test_a_click_beyond_reach_that_falls_on_the_same_star_lets_it_go(session):
    x, y = int(XS[2]), int(YS[2])
    session.pick("psf", x, y)
    assert not session.pick("psf", x + 4, y, near=2.0)
    assert session.picks["psf"] == []


def test_a_saturated_star_stays_where_it_was_clicked(session):
    x, y = int(XS[0]), int(YS[0])
    session.pick("psf", x, y, saturation=UPPER)
    assert session.picks["psf"] == [(x, y)]
    assert session.trouble(x, y, 21, UPPER) == "saturated"
    assert session.trouble(3, 100, 21) == "near the edge"
    assert session.trouble(int(XS[2]), int(YS[2]), 21, UPPER) == ""


def test_the_side_is_offered_from_a_star_that_is_not_saturated(session):
    assert session.suggested_size() is None
    session.pick("psf", XS[0], YS[0], saturation=UPPER)
    assert session.suggested_size(UPPER) is None
    session.pick("psf", XS[2], YS[2], saturation=UPPER)
    size = session.suggested_size(UPPER)
    assert size % 2 == 1 and 40 <= size <= 70           # 15 times some 3.6 px


def test_what_is_missing_is_said_with_what_to_do(session):
    for make in (lambda: session.extract_line(21), session.smooth_line, session.search_line,
                 session.match_line, session.compare_line, session.diagram):
        with pytest.raises(NotYet) as said:
            make()
        assert said.value.fix


def test_the_first_psf_takes_the_secondary_sources_and_the_next_the_stars_known(session):
    session.pick("psf", XS[2], YS[2])
    session.pick("secondary", XS[2] + 12, YS[2])
    first = session.extract_line(21)
    assert "--secondary" in first.line and "--known" not in first.line
    assert "--boxsize 0" in first.line                  # they are on their maxima already
    _found(session)
    again = session.extract_line(21)
    assert "--secondary" not in again.line
    for option in ("--known ", "--known-psf ", "--known-background "):
        assert option in again.line


def test_no_result_is_written_over_another(session):
    session.folder.mkdir()
    (session.folder / "field.psf1.fits").touch()
    (session.folder / "field.psf10.fits").touch()
    (session.folder / "field.psfstars12.coo").touch()
    assert session.new_name("psf", ".fits").name == "field.psf11.fits"


def test_a_psf_loaded_is_brought_to_a_total_of_one(session):
    fits.writeto("twice.fits", 2 * GOLD["input.psf"] / GOLD["input.psf"].sum())
    step = session.load_psf_line("twice.fits")
    assert step.name == "image_support" and "--normalize" in step.line
    fits.writeto("one.fits", GOLD["input.psf"] / GOLD["input.psf"].sum(dtype=float))
    assert session.load_psf_line("one.fits") is None
    assert session.psf.name == "one.fits"


def test_the_diagram_has_the_bright_stars_at_the_top(session):
    _found(session)
    session.other = session.folder / "other.ecsv"
    session.pairs = session.folder / "pairs.ecsv"
    Table({"flux1": [100.0, 1e4, -5.0], "flux2": [100.0, 1e3, 7.0]}).write(session.pairs)
    graph = session.diagram(zero1=25.0, zero2=25.0)
    points = [(m[0], m[1]) for m in graph.marklist]
    np.testing.assert_allclose(points, [(0.0, 20.0), (-2.5, 15.0)], atol=1e-12)
    assert graph.window[2] > graph.window[3]            # faint at the foot


def test_a_session_comes_back_and_says_what_is_gone(session):
    session.pick("psf", XS[2], YS[2])
    _found(session)
    again, gone = Session.back(session.state())
    assert gone == [] and again.picks == session.picks and again.table == session.table
    session.table.unlink()
    again, gone = Session.back(session.state())
    assert gone == ["field.sf1.ecsv"] and again.table is None


# -------------------------------------------------------------------- the panel

@pytest.fixture
def window(field, monkeypatch):
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("XDG_STATE_HOME", str(field / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(field / "config"))
    from harwood.viewer import _qt
    from harwood.viewer.window import HarwoodWindow

    _qt.application()
    made = HarwoodWindow()
    made.resize(1300, 850)
    made.show()
    _qt.set_window(made)
    yield made
    made.keeps_session = False
    made.close()
    _qt.set_window(None)


def _open(window, line="xstarfinder field.fits --output out"):
    ok, said = window.run_line(line)
    assert ok, said
    return window.views.currentWidget()


def test_the_whole_of_xstarfinder_by_its_buttons(window):
    panel = _open(window)
    assert not Path("out").exists(), "nothing is made before there is something to write"
    panel.fields["saturation"].setText(str(UPPER))
    for x, y in zip(XS, YS, strict=True):
        panel.pick("psf", float(x), float(y))
    assert panel.thumbs.count() == 4 and "⚠" in panel.thumbs.item(0).text()
    assert panel.do_noise() and panel.do_extract(), panel.status.text()
    assert panel.layer == "psf"
    assert panel.session.image.name == "field.repaired1.fits"
    assert panel.do_smooth() and panel.do_search(), panel.status.text()
    first = panel.session.table
    n = len(Table.read(first))
    assert n > 50 and panel.found.getData()[0].size == n
    for key, layer in zip("23456", ("psf", "background", "stars", "field", "residual"),
                          strict=True):
        panel.key(key)
        assert panel.layer == layer
    # the residual is the image less the synthetic field
    s = panel.session
    np.testing.assert_allclose(s.data("residual"), s.data("image") - s.data("field"),
                               atol=0.05)
    assert panel.do_extract(), panel.status.text()      # again, the neighbours taken out
    assert "--known" in s.history[-1]
    assert "psf_extract" in window.session.toPlainText()        # as if typed

    # the same stars moved: matched by three, all of them common
    t = Table.read(first)
    t["x"], t["y"], t["flux"] = t["x"] + 3.0, t["y"] - 2.0, t["flux"] * 1.5
    t.write("other.ecsv")
    panel.do_load_other("other.ecsv")
    panel.show_layer("image")
    x, y, flux = s.sources()
    for k in np.argsort(-flux)[:3]:
        panel.pick("reference", x[k], y[k])
    assert panel.do_match() and panel.do_compare(), panel.status.text()
    assert len(Table.read(s.pairs)) == n
    plot = panel.do_diagram()
    assert window.views.currentWidget() is plot
    assert plot.plot.getViewBox().yInverted()


def test_a_refusal_is_said_and_changes_nothing(window):
    panel = _open(window)
    assert not panel.do_extract() and panel.status.text()
    panel.pick("psf", float(XS[2]), float(YS[2]))
    panel.fields["psf_size"].setText("wide")
    assert not panel.do_extract() and "wide" in panel.status.text()
    panel.fields["psf_size"].setText("4")               # the task refuses it: 8 at least
    assert not panel.do_extract() and panel.status.text().startswith("✗")
    assert panel.session.psf is None and panel.steps.isEnabled()
    panel.fields["regions"].setText("2 by 3")
    assert not panel.do_extract() and "2 by 3" in panel.status.text()


def test_a_field_with_a_psf_for_each_region(window):
    panel = _open(window)
    panel.fields["psf_size"].setText("21")
    panel.fields["regions"].setText("2 x 1")
    assert panel.do_extract(), panel.status.text()
    assert panel.session.varies and panel._shown.shape == (21, 42)
    assert not panel.do_smooth(), "the halo is one PSF's"
    assert panel.do_search(), panel.status.text()


def test_starting_with_a_psf_and_a_list(window):
    from PySide6 import QtWidgets

    Table({"x": XS[2:] + 1.0, "y": YS[2:] - 1.0}).write("use.ecsv")
    panel = _open(window, "xstarfinder field.fits --psf psf.fits --stars use.ecsv")
    for _ in range(5):
        QtWidgets.QApplication.processEvents()
    # each on its maximum: the second star's is one to the right of where it is rounded to
    assert panel.session.picks["psf"] == [(float(XS[2]), float(YS[2])),
                                          (float(XS[3]) + 1, float(YS[3]))]
    assert panel.session.has("psf") and panel.layer == "psf"


def test_the_tab_closed_while_a_step_runs_is_no_harm(window):
    panel = _open(window)

    def runner(line):
        window.close_panel(panel)
        from shiboken6 import delete

        delete(panel)
        return True, ""

    panel.runner = runner
    assert panel.do_noise() is False


def test_the_session_of_the_window_keeps_the_tab(window):
    from harwood.viewer import session as kept

    panel = _open(window)
    panel.pick("psf", float(XS[2]), float(YS[2]))
    panel.kinds["reference"].click()
    panel.fields["threshold"].setText("5,4")
    panel.fields["deblend"].setChecked(True)
    where = kept.save(window)
    window.close_panel(panel)
    assert kept.restore(window, where) == []
    again = window.views.widget(1)
    assert again.session.picks == {"psf": [(float(XS[2]), float(YS[2]))], "secondary": [],
                                   "reference": []}
    assert again.fields["threshold"].text() == "5,4" and again.fields["deblend"].isChecked()
    assert again.clicks == "reference" and again.kinds["reference"].isChecked()


def test_the_blocks_follow_the_language(window, monkeypatch):
    from PySide6 import QtWidgets

    from harwood.core import i18n
    from harwood.viewer import lang

    monkeypatch.delenv("HARWOOD_LANG", raising=False)
    panel = _open(window)
    before = i18n.language()
    try:
        lang.switch("pt")
        QtWidgets.QApplication.processEvents()
        assert "Estrelas da PSF" in panel.kinds["psf"].text()
        assert panel.stars_note.text() == "ainda sem estrelas"
        # and no field is cut at the edge by the longer words
        assert panel._steps_view.viewport().width() >= panel.steps.minimumSizeHint().width()
    finally:
        lang.switch(before)


def test_without_a_screen_it_says_which_tasks_to_run(field, monkeypatch):
    from harwood.core import display
    from harwood.tasks.starfinder import Xstarfinder

    monkeypatch.setattr(display, "get", lambda *a, **k: object())
    with pytest.raises(ValueError, match="no screen here"):
        Xstarfinder().run(image="field.fits")
