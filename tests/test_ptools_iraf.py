"""ptools' catalogue tasks against IRAF 2.18's (tests/data/iraf_ptools: cases.py has the
sessions, run.py ran them in PyRAF). Where harwood differs on purpose, DIFFERENT says how."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from harwood.core import ptables, ptools, registry

DATA = Path(__file__).parent / "data" / "iraf_ptools"


def _module(name):
    spec = importlib.util.spec_from_file_location(f"iraf_ptools_{name}", DATA / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cases, inputs = _module("cases"), _module("inputs")
IRAF = json.loads((DATA / "ptools.json").read_text(encoding="utf-8"))

# What harwood refuses, with the words of its refusal. IRAF stops too, or says a line and
# leaves the file, or (r_none, n_real) says nothing.
REFUSED = {
    "pt_mix": "not a column",                     # IRAF leaves the column out unsaid
    "d_none": "names no field", "d_bad": "not in the catalogue",
    "d_notbool": "not true or false", "d_arrexpr": "say which one", "s_arr": "no 4",
    "r_none": "not in the catalogue", "n_real": "not an integer", "c_str": "not a number",
    "c_none": "not in the catalogue", "a_two": "is from", "a_mix": "is from",
    "a_one": "only one", "a_date": "is from", "p_len": "2 catalogues and 1 names",
    "p_cat": "is from", "p_other": "neither", "p_calc": "say which one",
    "v_expr": "say which one", "tb_selbad": "not a column", "tb_catmix": "is from",
    "tb_cattask": "is from",
}
# What harwood does and IRAF does not, each with a test of its own below.
DIFFERENT = {"d_star", "d_star2", "r_str", "r_strties", "c_type", "v_app", "tb_calc",
             "tb_calcnew", "pt_calc"}


def _run(name, args, kw):
    task = registry.get_task(name)
    fields = list(task.Params.model_fields)
    options = {{"cdfile": "cdfile", "pfile": "pfile", "pagwidth": "pagwidth"}.get(k, k):
               {"yes": True, "no": False}.get(v, v) for k, v in kw.items()}
    names = [f for f in fields if f not in options][:len(args)]
    given = dict(zip(names, args, strict=True))
    if isinstance(given[names[0]], str) and names[0] != "textfile":
        given[names[0]] = given[names[0]].split(",")
    return task.run(**given, **options)


def _ours(text):
    """The command with FITS tables where IRAF's were .tab."""
    return text.replace(".tab", ".fits") if isinstance(text, str) else text


@pytest.fixture
def folder(tmp_path, monkeypatch):
    inputs.write(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _session(tag):
    task, args, kw, keep = cases.CASES[tag]
    args = [_ours(a) for a in args]
    for name in ("t1", "t2", "als", "arr", "mag"):
        if any(f"{name}.fits" in a for a in args):
            ptables.write(f"{name}.fits", ptables.convert(ptools.read_lines(name)))
    if any(w in task for w in ("sort", "renumber", "calc")):
        kw = {**kw, "output": args[0]}            # IRAF's way: over the input
    return _run(task, args, kw), [_ours(k) for k in keep]


def _columns(text):
    """cdfile without what the .tab format adds: the - of %-12.3f, and blanks."""
    return text.replace("%-", "%").replace(" ", "")


def _switches(text):
    """pconvert writes the switches that are on as false."""
    for name in ("EMISSION", "RECENTER", "GRPSKY  "):
        text = text.replace(f"{name} b 0", f"{name} b 1")
    return text


@pytest.mark.parametrize("tag", [t for t in cases.CASES
                                 if t not in REFUSED and t not in DIFFERENT])
def test_the_same_as_iraf(tag, folder):
    result, keep = _session(tag)
    iraf = IRAF[tag]
    printed = "\n".join(result.stdout or [])
    if "cdfile" in cases.CASES[tag][2] or tag == "pt_dumph":
        assert _columns(printed) == _columns(_switches(iraf["stdout"]).rstrip("\n"))
    elif iraf["stdout"]:
        assert printed == iraf["stdout"].rstrip("\n")
    else:
        assert not printed
    for name, wanted in zip(keep, iraf["files"].values(), strict=True):
        if not name.endswith(".fits"):
            assert ptools.read_lines(name) == wanted.splitlines(True)
            continue
        table = ptables.read(name)
        columns, parameters, rows = wanted
        assert _columns("".join(ptables.dump_columns(table.columns))) == _columns(columns)
        if not parameters.startswith("XTENSION"):
            assert "".join(ptables.dump_parameters(table)) == _switches(parameters)
        assert "".join(ptables.dump_rows(table.columns, range(len(table)))) == rows


@pytest.mark.parametrize("tag", REFUSED)
def test_refused_with_a_reason(tag, folder):
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    with pytest.raises(ValueError, match=REFUSED[tag]) as error:
        _session(tag)
    assert error.value.fix
    for name, content in before.items():
        assert (folder / name).read_bytes() == content


# ------------------------------------------------------------ what differs on purpose

def test_an_empty_parameter_does_not_take_the_next_one_s_value(folder):
    ours = _session("d_star")[0].stdout
    iraf = IRAF["d_star"]["stdout"].splitlines()
    assert len(ours) == len(iraf) == 40
    names = [f.name for f in _keys("mag").fields]
    ours, iraf = ours[0].split("  "), iraf[0].split("  ")
    assert len(ours) == len(iraf) == len(names)
    different = {n: (a, b) for n, a, b in zip(names, ours, iraf, strict=True) if a != b}
    assert different == {"EXPOSURE": ('""', ""), "AIRMASS": ('""', ""), "FILTER": ('""', ""),
                         "OBSTIME": ('""', "poisson"), "GAIN": ('""', "14."),
                         "CCDREAD": ('""', "6.5")}


def _keys(name):
    keys = ptools.Keys()
    for _ in ptools.records(ptools.read_lines(name), keys):
        pass
    return keys


def test_a_pattern_asks_for_the_names_it_matches(folder):
    ours = _session("d_star2")[0].stdout
    iraf = IRAF["d_star2"]["stdout"].splitlines()
    assert len(iraf[0].split("  ")) == 55                    # every field before YCENTER
    assert ours == ["  ".join(line.split("  ")[-2:]) for line in iraf]


@pytest.mark.parametrize("tag, name, field", [("r_str", "mag", "serror"),
                                              ("r_strties", "als", "perror")])
def test_sorting_on_text_keeps_every_star(tag, name, field, folder):
    before = ptools.read_lines(name)
    _session(tag)
    after = ptools.read_lines(name)
    assert sorted(before) == sorted(after)
    words = [line.split() for line in ptools.dump(after, f"{field},id")]
    assert words == sorted(words, key=lambda w: w[0])
    lost = IRAF[tag]["files"][name].splitlines(True)         # IRAF writes headers instead
    assert lost.count(lost[0]) > 20 and len(lost) < len(before)


def test_an_integer_goes_in_a_real_field(folder):
    _session("c_type")
    assert set(ptools.dump(ptools.read_lines("als"), "mag")) == {"3.000\n"}


def test_appending_what_the_table_has_no_column_for(folder):
    result, _ = _session("v_app")
    assert "no column for SUM, AREA, MAG" in str(result.warnings[0])
    table = ptables.read("t1.fits")
    assert "".join(ptables.dump_rows(table.columns, range(15))) \
        == IRAF["v_app"]["files"]["t1.tab"][2]


@pytest.mark.parametrize("tag", ["tb_calc", "tb_calcnew", "pt_calc"])
def test_calc_takes_an_aperture_in_brackets(tag, folder):
    before = ptables.convert(ptools.read_lines("t1"))
    _session(tag)
    after = ptables.read("t1.fits")
    mag = before.column("mag[1]")
    new = after.column("snr" if tag == "tb_calcnew" else "mag[1]")
    wanted = {"tb_calc": mag.data + np.float32(2.5), "pt_calc": mag.data - 1,
              "tb_calcnew": np.float32(1.0857) / before.column("merr[1]").data}[tag]
    assert np.array_equal(new.data, wanted)


# ---------------------------------------------------------------------- the tables

@pytest.mark.parametrize("ending", ["fits", "ecsv"])
@pytest.mark.parametrize("name", ["t1", "t2", "als", "arr", "mag"])
def test_a_table_is_read_as_it_was_written(name, ending, folder):
    table = ptables.convert(ptools.read_lines(name))
    ptables.write(f"x.{ending}", table)
    again = ptables.read(f"x.{ending}")
    everything = [ptables.dump_columns, lambda c: ptables.dump_rows(c, range(len(table)))]
    for show in everything:
        assert [_columns(s) for s in show(again.columns)] \
            == [_columns(s) for s in show(table.columns)]
    assert ptables.dump_parameters(again) == ptables.dump_parameters(table)


def test_an_array_column_is_one_per_aperture(folder):
    from astropy.table import Table

    Table({"ID": [1, 2], "MAG": np.array([[15.0, 14.5], [np.nan, 16.0]], np.float32)}).write(
        "a.fits")
    table = ptables.read("a.fits")
    assert [c.name for c in table.columns] == ["ID", "MAG[1]", "MAG[2]"]
    assert ptables.select(table, "mag[1] < 20") == [0]
    assert ptables.select(table, "mag[2] < 20") == [0, 1]


@pytest.mark.parametrize("expression, wanted", [
    ("7 / 2", 3), ("-7 / 2", -3), ("7. / 2", 3.5), ("2 ** 3 ** 2", 512), ("-2 ** 2", -4),
    ("1 / 0", None), ("sqrt(-1.)", None), ("log10(100.)", 2), ("log(0.)", None),
    ("mod(7, 4)", 3), ("max(2, 3.5)", 3.5), ("sign(3, -1)", -3), ("dim(5, 3)", 2),
    ("nint(-2.5)", -3), ("int(2.9)", 2), ("sin(1.5707963)", 1), ("cube(3)", 27),
    ("if 1 < 2 then 5 else 6", 5), ("if 2.lt.1 then 5 else if 1 then 7 else 8", 7),
    ("!(1 == 1) || 2 != 3", 1), (".not. 1 .eq. 1", 0), ("indef + 1", None)])
def test_tcalc_s_arithmetic(expression, wanted, folder):
    table = ptables.calc(ptables.convert(ptools.read_lines("t1")), "new", expression, "d")
    column = table.column("new")
    assert column.null.all() == (wanted is None)
    if wanted is not None:
        assert column.data[0] == pytest.approx(wanted, abs=1e-6)


@pytest.mark.parametrize("expression", ["1 +", "(1", "1 2", "foo(1)", "mag[1] $ 2", "nada"])
def test_what_is_not_an_expression_says_so(expression, folder):
    table = ptables.convert(ptools.read_lines("t1"))
    with pytest.raises(ptools.CatalogError):
        ptables.calc(table, "new", expression)


# ----------------------------------------------------------------------- the files

def test_the_input_is_left_alone(folder):
    before = Path("t1").read_bytes()
    result = _run("txsort", ["t1", "mag"], {})
    assert Path("t1").read_bytes() == before
    assert result.outputs[0].parent.parent.name == "output"
    assert ptools.read_lines(result.outputs[0]) \
        == IRAF["r1"]["files"]["t1"].splitlines(True)


@pytest.mark.parametrize("where, names", [("a,b", ["a", "b"]), ("sorted/", ["t1", "t2"]),
                                          ("%t%s%", ["s1", "s2"])])
def test_the_ways_of_naming_the_output(where, names, folder):
    result = _run("txsort", ["t1,t2", "id"], {"output": where})
    assert [p.name for p in result.outputs] == names
    assert all(p.is_file() for p in result.outputs)


def test_a_table_without_an_ending_is_fits(folder):
    assert _run("pconvert", ["t1", "t1"], {}).outputs[0].name == "t1.fits"
    assert ptables.is_table("t1.fits") and ptools.is_text_catalogue("t1")


@pytest.mark.parametrize("task, name, words", [
    ("txdump", "t1.fits", "takes text"), ("tbdump", "t1", "takes tables"),
    ("pdump", "x.tab", "STSDAS"), ("pdump", "nada", "does not exist")])
def test_the_wrong_kind_of_file(task, name, words, folder):
    ptables.write("t1.fits", ptables.convert(ptools.read_lines("t1")))
    Path("x.tab").write_bytes(b"\0" * 100)
    with pytest.raises((ValueError, FileNotFoundError), match=words):
        _run(task, [name, "id"], {})


def test_istable(folder):
    ptables.write("t1.ecsv", ptables.convert(ptools.read_lines("t1")))
    assert registry.get_task("istable").run(infile=["t1", "t1.ecsv", "plain"]).data["kind"] \
        == ["text", "table", "other"]


def test_nothing_selected_is_said(folder):
    result = _run("txselect", ["t1", "o", "id < 0"], {})
    assert "no star of t1" in str(result.warnings[0])


def test_fewer_apertures_than_the_star_before(folder):
    """The apertures a record does not have are INDEF, not the last star's."""
    lines = ptools.read_lines("arr")
    first = next(i for i, line in enumerate(lines) if not line.startswith("#"))
    record = next(i for i in range(first, len(lines)) if not lines[i].endswith("\\\n")) + 1
    size = record - first
    second = lines[record:record + size]
    shorter = second[:-3] + [second[-3].rstrip("\n").rstrip("*\\").ljust(78) + "  \n"]
    rows = ptools.dump(lines[:record] + shorter, "id,mag")
    assert "INDEF" not in rows[0] and rows[1].split()[2:] == ["INDEF", "INDEF"]
