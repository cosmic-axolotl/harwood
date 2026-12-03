"""The interactive rvidlines, driven without a screen: lines marked and named as a
person would, the velocity fitted, the rest axis on top, and what q writes."""

import os

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from harwood.core import rvidlines as rv  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent / "data" / "iraf_rvidlines"))
from rvid_inputs import write  # noqa: E402


@pytest.fixture
def panel(tmp_path, monkeypatch):
    from harwood.viewer._qt import application
    from harwood.viewer.rvidlines_panel import RvidlinesPanel

    application()
    write(tmp_path)
    monkeypatch.chdir(tmp_path)
    session = rv.RvidlinesSession(rv.Source("galaxy.fits"), ftype="emission",
                                  logfile="rvid.log", autowrite=True, coordlist="lines.dat")
    return RvidlinesPanel(session)


def _mark(panel, wavelength, rest):
    panel._cursor = (wavelength, 0.0)
    panel.key("m")
    assert panel.session.state == "mark", "m asks for the rest wavelength"
    panel.command.setText(rest)
    panel._run_command()


def test_two_lines_named_give_the_velocity_and_the_rest_axis(panel):
    _mark(panel, 6579.9, "6562.82")
    _mark(panel, 6600.7, "6583.57")
    panel._cursor = (6500.0, 0.0)
    panel.key("f")
    session = panel.session
    assert session.redshift * rv.VLIGHT == pytest.approx(780, abs=5)
    assert "Lines=  2" in panel.said
    axis = panel.plot.getAxis("top")
    ticks = axis.tickValues(6400.0, 7000.0, 600)
    assert ticks and ticks[0][1], "the top axis has rest wavelengths once there is a z"
    rest = [session.zshift(v, 0) for v in ticks[0][1]]
    assert all(abs(r - round(r)) < 1e-6 for r in rest), "round at rest"
    panel.key("l")
    assert len(session.features) == 5, "the list's other three lines at that z"


def test_q_writes_the_log_and_the_record(panel, tmp_path):
    seen = []
    panel.finished.connect(lambda: seen.append(True))
    _mark(panel, 6579.9, "6562.82")
    panel.key("f")
    panel.key("q")
    assert seen
    assert (tmp_path / "rvid.log").read_text(encoding="utf-8").count("Vobs") == 1
    assert "redshift" in (tmp_path / "database" / "idgalaxy").read_text(encoding="utf-8")


def test_b_takes_the_cursor_for_the_components_and_the_background(panel):
    session = panel.session
    panel._cursor = (6579.9, 0.0)
    panel.key("b")
    panel._cursor = (6600.7, 0.0)
    panel.key("m")
    panel.key("q")
    assert session.state == "background1"
    panel._cursor = (6520.0, 101.0)
    panel.key("b")
    panel._cursor = (6650.0, 102.0)
    panel.key("b")
    assert session.state == "component"
    assert session.overlays, "the fit is drawn over the spectrum"
    panel.command.setText("6562.82 Ha")
    panel._run_command()
    panel.command.setText("6583.57 NII")
    panel._run_command()
    assert [f.label for f in session.features] == ["Ha", "NII"]
    assert {f.ftype for f in session.features} == {rv.GEMISSION}
