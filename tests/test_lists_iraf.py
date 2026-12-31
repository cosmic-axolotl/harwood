"""IRAF's lists package against IRAF 2.18: average, raverage, columns, lintran, table, tokens,
unique, words and rgcursor. tests/data/iraf_lists2 has the cases (li_cases.py), and what IRAF's
cl said (run.py -> lists.json)."""

from __future__ import annotations

import io
import json
import re
import shlex
import sys
from pathlib import Path

import numpy as np
import pytest

from harwood.core import graph as graphmod
from harwood.core import lists
from harwood.core.registry import get_task

HERE = Path(__file__).parent / "data" / "iraf_lists2"
GOLD = json.loads((HERE / "lists.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(HERE))
from li_cases import CASES, FILES  # noqa: E402

POSITIONAL = {"average": ["option"], "raverage": ["input", "nwin"], "rgcursor": [],
              "columns": ["filename", "numcols"], "table": ["input_files"]}
SHORT = {"begin": "begin_comment", "end": "end_comment", "min_sig": "min_sigdigits",
         "ignore": "ignore_comments"}
#: Where IRAF is wrong, or never ends; each has its own test below.
OTHERWISE = {"ra_odd", "ra_stdin_one_sort", "ra_unit", "ra_gaps", "co", "co_two", "co_more",
             "to", "to_no_newlines", "to_comments", "to_two", "to_strings", "to_long",
             "to_header", "to_open", "to_stdin", "wo_open", "wo_tick", "un_two", "un_last"}
LINTRAN = [c for c in CASES if CASES[c][0] == "lintran"]


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    for name, text in FILES.items():
        (tmp_path / name).write_text(text, encoding="utf-8", newline="\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    return tmp_path


def _run(case, monkeypatch):
    task, args, stdin = CASES[case]
    params, names = {}, list(POSITIONAL.get(task, ["files"]))
    for word in shlex.split(args):
        key, equals, value = word.partition("=")
        if equals:
            params[SHORT.get(key, key)] = value.replace("@", f"{case}.")
        elif word[-1] in "+-":
            params[SHORT.get(word[:-1], word[:-1])] = word[-1] == "+"
        else:
            name = names.pop(0)
            params[name] = [word] if name.endswith("files") else word
    if stdin and stdin.startswith("cursor="):
        params["cursor"] = stdin[7:]
    elif stdin and task == "average":
        params["input"] = [stdin]
    elif stdin:
        monkeypatch.setattr(sys, "stdin", io.StringIO(FILES[stdin]))
    return get_task(task).run(**params)


def _said(case) -> list[str]:
    """IRAF's lines but what went to the standard error, and the blank at a list's end."""
    lines = (GOLD[case]["out"] or "").split("\n")[:-1]
    if CASES[case][0] == "average":
        return [line.rstrip() for line in lines]
    return [x for x in lines if not re.match(r"Bad [xy] value|Not enough fields", x)]


@pytest.mark.parametrize("case", [c for c in CASES if c not in OTHERWISE | set(LINTRAN)
                                  and not re.match("av_[a-e]_", c)])
def test_the_same_as_iraf(case, monkeypatch):
    result = _run(case, monkeypatch)
    assert "\n".join(result.stdout or []) == "\n".join(_said(case))
    if "files" in GOLD[case]:
        assert [Path(p).read_text(encoding="utf-8") for p in result.outputs] == \
            GOLD[case]["files"]


def test_a_sample_is_added_to_and_taken_from(monkeypatch):
    for case in [c for c in CASES if re.match("av_[a-e]_", c)]:
        ours, iraf = _run(case, monkeypatch).stdout, _said(case)
        if case == "av_c_sub":          # rounding, in the twelfth digit of the sigma
            ours, iraf = ([float(v) for v in t[0].split()] for t in (ours, iraf))
            ours, iraf = pytest.approx(ours, rel=1e-10), iraf
        assert ours == iraf, case


def test_there_has_to_be_a_sample_to_add_to():
    with pytest.raises(Exception, match="no sample"):
        get_task("average").run(option="add", input=["more.txt"])


def test_average_of_a_list_that_begins_with_words(folder):
    """IRAF asks for the number again and again, and never ends."""
    (folder / "head.txt").write_text("mag err\n1.5 0.1\n2.5 0.1\n")
    result = get_task("average").run(input=["head.txt"])
    assert result.stdout == ["2. 0.70710678118655 2"]
    assert "1 lines do not begin" in result.warnings[0]


def test_a_small_scatter_about_a_large_mean(folder):
    """The sums in double precision have lost it."""
    values = [2446000.123, 2446000.124, 2446000.125, 2446000.126]
    (folder / "jd.txt").write_text("".join(f"{v}\n" for v in values))
    true = np.std(np.array(values) - 2446000.0, ddof=1)
    assert get_task("average").run(input=["jd.txt"]).data["sigma"] == pytest.approx(
        true, rel=1e-6)
    row = get_task("raverage").run(input="jd.txt", nwin=4).data["means"][0]
    assert row["sigma"] == pytest.approx(true, rel=1e-6)
    assert row["y"] == pytest.approx(np.mean(values), rel=1e-14)


# ------------------------------------------------------------ raverage

def test_one_point_has_no_scatter(monkeypatch):
    """IRAF's third is 3e-8, what its sums have left."""
    ours, iraf = _run("ra_unit", monkeypatch).stdout, _said("ra_unit")
    assert [k for k in range(12) if ours[k] != iraf[k]] == [2]
    assert ours[2] == "3. 1.2 0. 1"


def test_a_list_of_one_column_is_sorted_from_a_pipe_too(monkeypatch):
    """IRAF numbers the lines first, and then sorts by the numbers it gave: nothing moves,
    where its help says that it sorts before."""
    assert _run("ra_stdin_one_sort", monkeypatch).stdout == _said("ra_one_sort")
    assert _said("ra_stdin_one_sort") == _said("ra_one_col")


def test_indef_is_left_out(monkeypatch):
    """In IRAF every mean after it is INDEF."""
    result = _run("ra_gaps", monkeypatch)
    assert result.stdout[1:] == ["3.5 35. 7.071067811865475 2", "4.5 45. 7.071067811865475 2"]
    assert result.stdout[0].startswith("2. 20. ") and "INDEF" in result.warnings[0]


def test_a_word_that_only_begins_as_a_number_is_none(monkeypatch):
    result = _run("ra_odd", monkeypatch)
    iraf = _said("ra_odd")
    assert result.stdout[:2] == iraf[:2] and result.stdout[2] == iraf[5]
    assert "3 lines" in result.warnings[0]


def test_a_window_longer_than_the_list_says_so(monkeypatch):
    assert "12 points" in _run("ra_window", monkeypatch).warnings[0]


# ------------------------------------------------------------- columns

@pytest.mark.parametrize("case", ["co", "co_two", "co_more"])
def test_an_indented_comment_is_no_line_of_data(case, monkeypatch):
    result = _run(case, monkeypatch)
    ours = [Path(p).read_text(encoding="utf-8") for p in result.outputs]
    iraf = ["".join(text.splitlines(True)[:-1]) for text in GOLD[case]["files"]]
    assert ours == iraf


def test_columns_counts_them_and_does_not_write_over(folder):
    result = get_task("columns").run(filename="columns.txt")
    assert [Path(p).name for p in result.outputs] == ["col.1", "col.2", "col.3"]
    assert "fewer than 3" in result.warnings[0] and "more than 3" in result.warnings[1]
    with pytest.raises(FileExistsError, match="col.1"):
        get_task("columns").run(filename="columns.txt")


# ------------------------------------------------------------- lintran

@pytest.mark.parametrize("case", LINTRAN)
def test_lintran_is_iraf_s_where_its_number_fits(case, monkeypatch):
    """With IRAF's degrees, in single precision. A number longer than its field has ** in
    IRAF, or fewer digits than it should; here it is whole."""
    monkeypatch.setattr(lists.Linear, "DEGREES", float(np.float32(57.29577951)))
    ours, iraf = _run(case, monkeypatch).stdout, _said(case)
    assert len(ours) == len(iraf)
    fixed = 0
    for mine, theirs in zip(ours, iraf, strict=True):
        if mine == theirs:
            continue
        a, b = mine.split(), theirs.split()
        assert len(a) == len(b)
        for one, other in zip(a, b, strict=True):
            if one != other:
                assert len(one) > len(other)
                if "*" not in other:
                    step = 0.51 * 10.0 ** -len(other.partition(".")[2]) if "E" not in other \
                        else 0.051 * 10 ** float(other.partition("E")[2])
                    assert abs(float(one) - float(other)) <= step
                fixed += 1
    assert fixed <= 7


def test_ninety_degrees_are_ninety(folder):
    (folder / "far.txt").write_text("0.0000000 100000.0000000\n100000.0000000 0.0000000\n")
    out = get_task("lintran").run(files=["far.txt"], angle=90).stdout
    got = np.array([[float(v) for v in line.split()] for line in out])
    assert np.allclose(got, [[-1e5, 0], [0, 1e5]], atol=1e-9)


def test_lintran_says_which_lines_it_left(monkeypatch):
    said = " ".join(str(w) for w in _run("li", monkeypatch).warnings)
    assert "line 11" in said and "at line 9" in said and "at line 10" in said


# ------------------------------------------------- tokens, words, unique

@pytest.mark.parametrize("case", ["to", "to_no_newlines", "to_two", "to_strings", "to_stdin"])
def test_an_empty_string_is_empty(case, monkeypatch):
    """IRAF writes the string before it again."""
    ours, iraf = _run(case, monkeypatch).stdout, _said(case)
    assert len(ours) == len(iraf)
    changed = [k for k in range(len(ours)) if ours[k] != iraf[k]]
    assert [ours[k] for k in changed] == ['""']
    assert iraf[changed[0]] in iraf[:changed[0]]


def test_an_empty_string_with_none_before(monkeypatch):
    ours = _run("to_comments", monkeypatch).stdout
    where = ours.index('""')
    assert ours[:where] == _said("to_comments")[:where]


def test_a_comment_of_many_lines(monkeypatch):
    """IRAF never ends."""
    result = _run("to_long", monkeypatch)
    assert result.stdout == ["a", "b", "", "c"]
    assert "ends inside a comment" in result.warnings[0]


def test_a_comment_of_many_signs(monkeypatch):
    assert _run("to_header", monkeypatch).stdout == ["", "a", "", "b", ""]


def test_signs_of_comments_in_strings_and_quotes_in_comments(folder):
    (folder / "q.txt").write_text('a "#" b # c\n')
    assert get_task("tokens").run(files=["q.txt"]).stdout == ["a", '"#"', "b", ""]
    (folder / "q.c").write_text('a /* don\'t "stop */ b /***/ c\n')
    assert get_task("tokens").run(files=["q.c"], begin_comment="/*",
                                  end_comment="*/").stdout == ["a", "b", "/***/", "c", ""]


def test_quotes_left_open(monkeypatch):
    """The end of the line is not in the string."""
    assert _run("to_open", monkeypatch).stdout == ["start", '"not closed"', "", "next", "line",
                                                   ""]
    for case in ("wo_open", "wo_tick"):
        assert _run(case, monkeypatch).stdout == [x for x in _said(case) if x]


def test_a_last_line_without_its_end_is_the_same_line(monkeypatch):
    result = _run("un_last", monkeypatch)
    assert result.stdout == ["x"] and result.data["dropped"] == 2
    assert _run("un_two", monkeypatch).stdout[-1] == "x"


# --------------------------------------------------------------- table

def test_a_text_that_is_cut_is_told(monkeypatch):
    assert "1 texts are longer" in _run("ta_long", monkeypatch).warnings[0]
    with pytest.raises(Exception, match="before it begins"):
        get_task("table").run(input_files=["names.txt"], first_col=50, last_col=20)


# ------------------------------------------------------------ rgcursor

def _panel(**log):
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    from harwood.viewer import _qt
    from harwood.viewer.graph_panel import CursorPanel

    _qt.application()
    graph = graphmod.Graph("a graph", **log).line([1, 100], [1, 1000])
    graph.window = (1.0, 100.0, 1.0, 1000.0)
    return CursorPanel(graph)


def _press(panel, text, control=False):
    from PySide6 import QtCore, QtGui

    held = QtCore.Qt.KeyboardModifier
    panel.eventFilter(panel.plot, QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, 0, held.ControlModifier if control else held.NoModifier,
        text))


def test_the_window_writes_reads_as_iraf_does():
    panel = _panel()
    ended = []
    panel.finished.connect(lambda: ended.append(True))
    panel._cursor = (234.435, 78.9292)
    for key in (" ", "q", "?"):
        _press(panel, key)
    _press(panel, ":")
    panel._cursor = (1.0, 2.0)          # the mouse goes on while the command is typed
    panel.command.setText(":radius 7")
    panel._commanded()
    assert panel.lines == ["234.435 78.9292 1 \\40", "234.435 78.9292 1 q",
                           "234.435 78.9292 1 ?", "234.435 78.9292 1 : radius 7"]
    assert not ended
    _press(panel, "\x04", control=True)
    assert ended


def test_a_log_axis_gives_the_values():
    panel = _panel(logx=True, logy=True)
    panel._cursor = (1.0, 2.0)
    _press(panel, "a")
    assert panel.lines == ["10. 100. 1 a"]


def test_rgcursor_needs_a_graph_and_a_screen(monkeypatch):
    with pytest.raises(Exception, match="no graph to point at"):
        get_task("rgcursor").run()
    graphmod.remember(graphmod.Graph("a graph").line([1, 2], [1, 2]))
    monkeypatch.setenv("HARWOOD_DISPLAY", "headless")
    with pytest.raises(Exception, match="no window"):
        get_task("rgcursor").run()
