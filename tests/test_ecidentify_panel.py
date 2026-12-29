"""The echelle's identify in its window, without a screen: the keys a person presses, and the
wavelengths they type. What the keys do is held to IRAF in test_ecidentify_iraf.py."""

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from harwood.core import ecidentify, ecsession  # noqa: E402
from harwood.core.registry import get_task  # noqa: E402

DATA = Path(__file__).parent / "data" / "iraf_ecidentify"
#: order as an aperture, the pixel of two lines and their wavelengths
MARKS = {1: ((405.58, 5203.8474), (423.43, 5205.1522)),
         5: ((179.97, 5002.0972), (202.41, 5003.6785)),
         10: ((31.21, 4778.297), (473.53, 4808.1351))}


@pytest.fixture
def frame(tmp_path, monkeypatch):
    from harwood.core import spectrum

    monkeypatch.chdir(tmp_path)
    with np.load(DATA / "arcs.npz") as stored:
        arc = stored["arc1"]
    spectrum.write(tmp_path / "arc1.fits", [
        spectrum.Aperture(number=i, pixel=np.arange(1.0, 513.0), flux=row.astype(float),
                          beam=i, centre=i * 10 + 2.5, low=-2.5, high=2.5)
        for i, row in enumerate(arc, 1)])
    return tmp_path


def _type(panel, text):
    panel.command.setText(str(text))
    panel._run_command()


def _solve(panel):
    for order, marks in MARKS.items():
        panel.key("o")
        _type(panel, order)
        for pixel, wavelength in marks:
            panel._cursor = (pixel, 0.0)
            panel.key("m")
            _type(panel, wavelength)
    panel.key("f")
    assert panel.stack.currentWidget() is panel.fit_panel, "the fit takes the keys"
    panel.fit_panel.key("q")
    assert panel.stack.currentWidget() is panel.page
    panel.key("l")
    panel.key("f")
    panel.fit_panel.key("q")


def _run(monkeypatch, person, **options):
    """The task as it opens for a person, who does `person(panel)`."""
    from harwood.viewer import identify_panel
    from harwood.viewer._qt import application

    application()
    monkeypatch.setattr(identify_panel, "run",
                        lambda session, title: person(identify_panel.IdentifyPanel(session)))
    return get_task("ecidentify").run(images="arc1", coordlist=str(DATA / "thorium.dat"),
                                      **options)


def test_marked_in_the_window_it_is_the_solution_of_the_keys_file(frame, monkeypatch):
    def person(panel):
        _solve(panel)
        panel.key("q")
        if not panel.session.write:
            panel.key("y")

    result = _run(monkeypatch, person, autowrite=True)
    record = ecidentify.read_record("arc1", ".")
    assert result.data["used"] > 20 and result.data["rms"] < 1.0
    assert record.ecf.offset == result.data["offset"]
    assert (frame / "database" / "ecarc1").exists()


def test_the_window_shows_this_tasks_keys_and_goes_from_order_to_order(frame, monkeypatch):
    def person(panel):
        assert panel.help is ecsession.HELP
        first = panel.session.ec.line
        panel.key("k")
        assert panel.session.ec.line == first + 1
        panel.key("j")
        assert panel.session.ec.line == first
        _solve(panel)
        panel.key("f")
        assert panel.fit_panel.help is ecsession.FIT_HELP
        panel.fit_panel.key("q")
        panel.key("q")

    _run(monkeypatch, person, autowrite=True)


def test_closed_with_nothing_marked_it_writes_nothing(frame, monkeypatch):
    result = _run(monkeypatch, lambda panel: panel.key("q"))
    assert not (frame / "database" / "ecarc1").exists()
    assert any("nothing was written" in str(w) for w in result.warnings)


def test_a_key_the_echelle_does_not_have_is_left_alone(frame, monkeypatch):
    def person(panel):
        known = dict(ecsession.HELP)
        spare = next(k for k in "abcdefghijklmnopqrstuvwxyz" if k not in known)
        assert not panel.key(spare)
        panel.key("q")

    _run(monkeypatch, person)


def test_the_list_is_read_for_every_order(frame, monkeypatch):
    def person(panel):
        _solve(panel)
        orders = {f.ap for f in panel.session.ec.features}
        assert len(orders) >= 8, "l marks the list's lines in all of them"
        panel.key("q")

    _run(monkeypatch, person)
