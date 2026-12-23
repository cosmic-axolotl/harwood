"""bplot against IRAF 2.18's: what it prints, what it logs, the spectra i writes and each
graph's window, title and label, on the cases of tests/data/iraf_bplot (run.py)."""

from __future__ import annotations

import base64
import importlib.util
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from harwood.core import bplot, splot
from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_bplot"
GOLD = json.loads((HERE / "bplot.json").read_text(encoding="utf-8"))


def _load(name: str):
    """A module of the reference's directory, by its path: others have a run.py too."""
    spec = importlib.util.spec_from_file_location(f"bplot_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cases, inputs = _load("bp_cases"), _load("run").inputs
CASES, EQW, GFIT, Q = cases.CASES, cases.EQW, cases.GFIT, cases.Q

DATE = re.compile(r"[A-Z][a-z]{2} [ \d]\d [ \d]\d:\d\d ")
#: What is not as IRAF's on purpose: a key whose question was given no answer stops with the
#: parameter to give, where IRAF goes on with an empty name or a zero; and p's end left out
#: is INDEF, so that dw counts, where bplot.cl's wend=0 is taken for the end.
OURS = {"write_none": "new_image", "next_none": "next_image"}


def _run(case):
    images, params, hidden, cursors = CASES[case]
    inputs(Path("."))
    for i, text in enumerate(cursors or []):
        Path(f"cur{i}").write_text(text)
    given = {**params, **hidden}
    given["nsum"] = str(given.get("nsum", 1))
    if cursors:
        given["cursor"] = ",".join(f"cur{i}" for i in range(len(cursors)))
    return get_task("bplot").run(images=[images], graphics="graphs", **given)


@pytest.mark.parametrize("case", [c for c in CASES if c not in OURS and c != "linear_dw"])
def test_bplot_is_iraf_s(case, monkeypatch):
    frames, told = [], []
    seen = bplot.run

    def watched(*args):
        for done in seen(*args):
            frames.extend(done.session.graphs)
            told.append((done.session.out, done.session.err))
            yield done

    monkeypatch.setattr(bplot, "run", watched)
    result = _run(case)
    gold = GOLD[case]
    assert DATE.sub("DATE ", "".join(o for o, _ in told)) == DATE.sub("DATE ", gold["out"])
    if case not in ("missing", "colon"):    # slist's warning; the terminal's page clearing
        assert "".join(e for _, e in told).strip() == gold["err"].strip()
    log = Path("splot.log")
    ours = log.read_text().splitlines() if log.exists() else None
    assert (ours and [DATE.sub("DATE ", x) for x in ours]) == (
        gold["log"] and [DATE.sub("DATE ", x) for x in gold["log"]])
    assert len(frames) == len(gold["frames"])
    for a, b in zip(frames, gold["frames"], strict=True):
        rel = 2e-5 if a.get("icfit") else 2e-7
        assert a["window"] == pytest.approx(b["window"], rel=rel, abs=1e-7)
        assert a["title"] in b["text"]
    for name, spectrum in gold["written"].items():
        theirs = np.frombuffer(base64.b64decode(spectrum["data"]), ">f4")
        assert np.array_equal(np.ravel(fits.getdata(name)), theirs), name
    graphs = [p for p in result.outputs if p.suffix == ".svg"]
    assert len(graphs) == len(frames)
    for path in graphs:
        ET.fromstring(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", list(OURS))
def test_a_question_with_no_answer_says_what_to_give(case):
    with pytest.raises(ValueError, match=OURS[case]) as said:
        _run(case)
    assert "--" + OURS[case].replace("_", "-") in said.value.fix


def test_the_step_counts_when_one_end_is_left_out(monkeypatch):
    seen, windows = bplot.run, []

    def watched(*args):
        for done in seen(*args):
            windows.extend(g["window"] for g in done.session.graphs)
            yield done

    monkeypatch.setattr(bplot, "run", watched)
    _run("linear_dw")
    x1, x2 = windows[-1][:2]                # 5000 to 5798, and 3% about them
    assert (x1, x2) == pytest.approx((5000 - 0.03 * 798, 5798 + 0.03 * 798), abs=0.1) or \
        x1 < 5000 < 5798 < x2 < 5850


def test_the_graphs_go_to_the_run_s_directory_named_by_the_spectrum():
    inputs(Path("."))
    Path("a").write_text(EQW)
    Path("b").write_text(GFIT)
    result = get_task("bplot").run(images=["ms.fits", "one.fits"], cursor="a,b")
    names = [p.name for p in result.outputs]
    assert names == ["ms.0001.svg", "ms.0002.svg", "ms.0003.svg", "one.0002.svg", "splot.log"]
    assert result.outputs[0].parent.parent.name == "output"
    # what the keys drew is on the page: e's two lines, k's curve and continuum
    count = [p.read_text().count("<polyline") for p in result.outputs[:4]]
    assert count == [3, 3, 3, 3]


def test_only_the_last_page_when_asked():
    inputs(Path("."))
    Path("a").write_text("0 0 1 s\n" + Q)
    every = get_task("bplot").run(images=["one.fits"], cursor="a", graphics="x", boxsize=3)
    assert [p.name for p in every.outputs] == ["one.0002.1.svg", "one.0002.2.svg"]
    last = get_task("bplot").run(images=["one.fits"], cursor="a", graphics="y", boxsize=3,
                                 pages="last")
    assert [p.name for p in last.outputs] == ["one.0002.svg"]
    assert last.outputs[0].read_text() == every.outputs[1].read_text()


def test_each_spectrum_written_to_a_name_of_its_own():
    inputs(Path("."))
    Path("a").write_text("0 0 1 i\n" + Q)
    get_task("bplot").run(images=["ms.fits"], cursor="a", new_image="{image}_{ap}")
    assert sorted(p.name for p in Path(".").glob("ms_*.fits")) == [
        "ms_1.fits", "ms_2.fits", "ms_3.fits"]


def test_what_cannot_be_plotted_is_said():
    inputs(Path("."))
    with pytest.raises(ValueError, match="no spectrum"):
        get_task("bplot").run(images=["ms.fits"], apertures="9")
    with pytest.raises(FileNotFoundError):
        get_task("bplot").run(images=["ms.fits"], cursor="nokeys")
    result = get_task("bplot").run(images=["nothere.fits", "one.fits"])
    assert "nothere.fits" in str(result.warnings[0]) and len(result.outputs) == 1


def test_labels_and_marks_are_on_the_page():
    session = splot.Splot({"save_file": "", "nsum": (1, 1)})
    inputs(Path("."))
    session.run(["one.fits"], splot.cursor_reads(
        f"6500 2000 1 :label here\n6563 3000 1 :mabove Ha\n{Q}"))
    svg = bplot.page(session.graphs[-1]).svg()
    assert ">here<" in svg and ">Ha<" in svg
