"""pexamine and pttest as tasks, and pexamine's window: the same keys over the plot and the
image give what the cursor files give."""

from __future__ import annotations

import gzip
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from harwood.core import images, pexamine, ptools
from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_ptools"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


inputs = _load("inputs")
_load("pex_cases")                      # pex_inputs takes the stars from it
pex_inputs = _load("pex_inputs")


@pytest.fixture
def folder(tmp_path, monkeypatch):
    inputs.write(tmp_path)
    pex_inputs.write(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _ids(path):
    return [int(r) for r in ptools.dump(ptools.read_lines(path), "id")]


def _keys(folder, *lines):
    (folder / "g.cur").write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return "g.cur"


def test_pttest_writes_iraf_s_log(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = get_task("pttest").run({"rootname": "w"})
    iraf = gzip.decompress((HERE / "pttest.log.gz").read_bytes()).decode()
    assert Path("w.log").read_text(encoding="utf-8").splitlines() == iraf.splitlines()
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(p.name for p in result.outputs)
    with pytest.raises(ValueError, match="already exists"):
        get_task("pttest").run({"rootname": "w"})


def test_the_task_deletes_and_leaves_the_input(folder):
    before = Path("mag").read_bytes()
    result = get_task("pexamine").run({
        "input": "mag", "output": "good", "deletions": "bad",
        "gcommands": _keys(folder, "20 0 1 )", "0 0 1 f", "0 0 1 e"), "graphs": "plots/p"})
    assert Path("mag").read_bytes() == before
    assert result.data["deleted"] == len(_ids("bad")) > 0
    assert sorted(_ids("good") + _ids("bad")) == sorted(_ids("mag"))
    assert Path("plots/p_1.svg").exists() and Path("plots/p_2.svg").exists()


def test_what_was_not_done_is_said(folder):
    run = get_task("pexamine").run
    marked = run({"input": "mag", "output": "o",
                  "gcommands": _keys(folder, "20 0 1 )", "0 0 1 e")})
    assert any("marked and not deleted" in str(w) for w in marked.warnings)
    ended = run({"input": "mag", "output": "o2", "gcommands": _keys(folder, "0 0 1 h")})
    assert any("without e or q" in str(w) for w in ended.warnings)
    assert not Path("o2").exists()
    for wrong, said in (({"input": "nothing"}, "does not exist"),
                        ({"input": "mag", "gcommands": "none.cur"}, "cursor file"),
                        ({"input": "mag", "gcommands": "g.cur", "set": ["nbins"]},
                         "plot.name=value"),
                        ({"input": "mag", "gcommands": "g.cur", "set": ["histplot.bins=3"]},
                         "not a parameter")):
        with pytest.raises((ValueError, FileNotFoundError), match=said):
            run(wrong)


def test_the_window_does_what_the_cursor_files_do(folder):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from harwood.viewer._qt import application
    from harwood.viewer.pexamine_panel import PexaminePanel

    app = application()
    data = images.read(folder / "stars.fits")[0]
    session = pexamine.Session(folder / "mag", data, "stars.fits")
    panel = PexaminePanel(session)
    panel.resize(1180, 760)
    panel.show()
    app.processEvents()
    x, y = (v.astype(float) for v in session.xy)
    star = int(np.flatnonzero((x < pexamine.INDEF) & (y < pexamine.INDEF))[4])
    # zoomed on one star, d takes that one, and the zoom stays
    panel.graph.plot.setRange(xRange=(x[star] - .01, x[star] + .01),
                              yRange=(y[star] - .01, y[star] + .01), padding=0)
    view = panel.graph.plot.getViewBox().viewRange()
    panel._at["g"] = (float(x[star]) + .001, float(y[star]))
    panel.key("d", "g")
    assert list(np.flatnonzero(session.flags == pexamine.MARK)) == [star]
    assert np.allclose(panel.graph.plot.getViewBox().viewRange(), view)
    assert len(panel.crosses.data) == 1
    xs, ys = session.positions
    other = int(np.flatnonzero((xs < pexamine.INDEF) & (session.flags == 0))[7])
    panel._at["i"] = (float(xs[other]), float(ys[other]))
    panel.key("d", "i")
    panel.key("r", "i")
    assert session.frames[-1].kind == "radplot"
    panel.key("x", "i")
    panel.key("b", "g")
    panel.key("b", "i")                                     # the other corner, elsewhere
    assert session.waiting and session.waiting[0] == "b"
    panel.key("b", "g")
    panel._over = "g"
    panel.command.setText(":nbins 7")
    panel._run_command()
    panel.key("h", "g")
    panel.key("s", "i")
    panel.key("c", "i")
    panel.key("f", "i")
    ended = []
    panel.finished.connect(lambda: ended.append(True))
    panel.key("e", "i")
    assert ended and session.ended == "exit"
    assert {star, other} <= set(np.flatnonzero(session.flags == pexamine.DELETE))

    lines = []
    for cursor in "gi":
        (folder / f"{cursor}.cur").write_text("\n".join(session.typed[cursor]) + "\n",
                                              encoding="utf-8")
        lines.append(pexamine.read_cursor(folder / f"{cursor}.cur"))
    again = pexamine.Session(folder / "mag", data, "stars.fits")
    pexamine.drive(again, *lines)
    assert again.ended == "exit"
    assert np.array_equal(again.flags, session.flags)
    assert [f.kind for f in again.frames] == [f.kind for f in session.frames]
    panel.close()
